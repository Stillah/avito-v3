"""Implicit-feedback ALS (iALS) with event weights and exponential time decay."""

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from src.candgen.factorization import rank_factors


def weighted_events(events, cutoff, half_life_days):
    """Keep individual interactions until the per-category aggregation."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    time = pl.col("event_time_offset_us")
    weights = {"view": 1.0, "favorite": 5.0, "first_text_message": 10.0}
    weight = pl.col("event_type").replace_strict(weights, return_dtype=pl.Float64)
    decay = pl.lit(2.0).pow((time - cutoff) / (half_life_days * 86_400_000_000))
    return events.filter(
        time < cutoff, pl.col("event_type").is_in(list(weights))
    ).select("catalog_cat", "user_id", "item_id", weight=weight * decay)


def _cg_update(confidence, x, y, regularization, steps=3):
    """Warm-started iALS conjugate gradient, one independent solve per row.

    C stores observed confidences only. Missing entries have confidence one
    and preference zero. The shared Gram matrix accounts for that unit weight.
    """
    import torch

    gram = y.T @ y
    gram.diagonal().add_(regularization)
    extra = confidence.values() - 1

    def product(v):
        # Compute only the observed entries of v @ y.T. Never form the dense
        # buyer-by-listing matrix or one factors-by-factors matrix per row.
        dots = torch.sparse.sampled_addmm(confidence, v, y.T, beta=0)
        dots.values().mul_(extra)
        return torch.sparse.addmm(v @ gram, dots, y)

    r = torch.sparse.mm(confidence, y) - product(x)
    p = r.clone()
    rr = (r * r).sum(dim=1, keepdim=True)
    for _ in range(steps):
        ap = product(p)
        denom = (p * ap).sum(dim=1, keepdim=True)
        step = torch.where((rr > 1e-20) & (denom > 0), rr / denom, 0)
        x.addcmul_(p, step)
        r.addcmul_(ap, step, value=-1)
        new_rr = (r * r).sum(dim=1, keepdim=True)
        p.mul_(new_rr / rr.clamp_min(1e-20)).add_(r)
        rr = new_rr


def _fit_cuda(matrix, factors, epochs, regularization, rng):
    """Fit both sides on CUDA using the CPU solver's initialization and CG budget."""
    import torch

    def sparse(m):
        return torch.sparse_csr_tensor(
            m.indptr,
            m.indices,
            m.data,
            size=m.shape,
            device="cuda",
            check_invariants=True,
        )

    def initial(n):
        values = rng.random((n, factors), dtype=np.float32) * 0.01
        return torch.from_numpy(values).to("cuda")

    forward, reverse = sparse(matrix), sparse(matrix.T.tocsr())
    x, y = initial(matrix.shape[0]), initial(matrix.shape[1])
    for _ in range(epochs):
        _cg_update(forward, x, y, regularization)
        _cg_update(reverse, y, x, regularization)
    if not (torch.isfinite(x).all() & torch.isfinite(y).all()).item():
        raise FloatingPointError("Non-finite CUDA iALS factors")
    return x.cpu().numpy(), y.cpu().numpy()


def recommend(
    events,
    groups,
    contacts,
    *,
    cutoff,
    epochs=15,
    factors=64,
    seed=42,
    device="cpu",
    alpha=10.0,
    regularization=0.05,
    half_life_days=2.0,
    timings=None,
    return_scores=False,
    score_items=None,
):
    """Fit observed-pair confidence 1 + alpha * sum(decayed event weights)."""
    if alpha <= 0 or regularization < 0:
        raise ValueError("Use positive alpha and nonnegative regularization")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA iALS requires PyTorch with an available CUDA device"
            )
    elif device == "cpu":
        from implicit.cpu.als import AlternatingLeastSquares
    else:
        raise ValueError("Expected device 'cpu' or 'cuda'")

    def train(users, items, part, category_seed):
        confidence = (1 + alpha * part["weight"].to_numpy()).astype(np.float32)
        matrix = csr_matrix((confidence, (users, items)))
        rng = np.random.default_rng(category_seed)
        if device == "cuda":
            return _fit_cuda(matrix, factors, epochs, regularization, rng)
        model = AlternatingLeastSquares(
            factors=factors,
            iterations=epochs,
            regularization=regularization,
            alpha=1.0,
            random_state=rng,
        )
        model.fit(matrix, show_progress=False)
        return model.user_factors, model.item_factors

    weighted = weighted_events(events, cutoff, half_life_days)
    return rank_factors(
        weighted,
        groups,
        contacts,
        train,
        seed,
        timings,
        return_scores=return_scores,
        score_items=score_items,
    )
