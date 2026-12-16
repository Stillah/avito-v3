"""Personalized PageRank on the weighted buyer-listing graph, per microcategory."""

from time import perf_counter

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix

from src.candgen.als import weighted_events
from src.candgen.factorization import _top_indices
from src.metrics import MAX_K

QUERY = ["user_id", "catalog_cat", "anchor_item_id"]
SCHEMA = {
    **dict.fromkeys(QUERY, pl.Int32),
    "ids": pl.List(pl.Int32),
    "scores": pl.List(pl.Float32),
}


def _transition(edges, device):
    """Return the transpose of the row-normalized sparse transition matrix."""
    transposed = edges.T.tocsr()
    degree = np.asarray(edges.sum(axis=1)).ravel()
    transposed.data /= degree[transposed.indices]
    return torch.sparse_csr_tensor(
        transposed.indptr,
        transposed.indices,
        transposed.data,
        size=transposed.shape,
        device=device,
        check_invariants=True,
    )


def _walk(to_buyers, to_items, query, restart, steps):
    """Each column is one request. Restart after a listing -> buyer -> listing step."""
    state = query
    for _ in range(steps):
        buyers = torch.sparse.mm(to_buyers, state)
        state = torch.sparse.mm(to_items, buyers)
        state.mul_(1 - restart).add_(query, alpha=restart)
    return state


def _indices(keys, values):
    indices = np.searchsorted(keys, values)
    if np.any(indices == len(keys)) or not np.array_equal(keys[indices], values):
        raise ValueError("Request buyer or anchor missing from the category graph")
    return indices


def _category(
    part,
    requests,
    blocked,
    *,
    device,
    restart,
    anchor_weight,
    steps,
    batch_size,
    penalties,
    k,
):
    users, u = np.unique(part["user_id"].to_numpy(), return_inverse=True)
    items, i = np.unique(part["item_id"].to_numpy(), return_inverse=True)
    weights = part["weight"].to_numpy().astype(np.float32)
    edges = csr_matrix((weights, (u, i)), shape=(len(users), len(items)))
    to_buyers = _transition(edges.T.tocsr(), device)
    to_items = _transition(edges, device)
    degree = np.asarray(edges.sum(axis=0)).ravel()
    scales = {p: (1.0 + degree) ** -p for p in penalties if p}
    rows = {p: [] for p in penalties}
    chunks = {p: [] for p in penalties}
    processed = 0

    for batch in requests.iter_slices(batch_size):
        buyers = _indices(users, batch["user_id"].to_numpy())
        anchors = _indices(items, batch["anchor_item_id"].to_numpy())
        # Only this batch of queries is dense. Keep the full graph sparse.
        query = edges[buyers].toarray()
        query *= (1 - anchor_weight) / query.sum(axis=1, keepdims=True)
        query[np.arange(len(buyers)), anchors] += anchor_weight
        state = _walk(
            to_buyers,
            to_items,
            torch.from_numpy(query.T.copy()).to(device),
            restart,
            steps,
        )
        scores = state.T.contiguous().cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite PageRank scores")
        for key, anchor, row in zip(batch.select(QUERY).iter_rows(), anchors, scores):
            row[anchor] = 0
            if key[0] in blocked:
                ids = np.asarray(blocked[key[0]], dtype=items.dtype)
                indices = np.searchsorted(items, ids).clip(max=len(items) - 1)
                row[indices[items[indices] == ids]] = 0
            for p in penalties:
                values = row * scales[p] if p else row
                top = _top_indices(values, k)
                top = top[values[top] > 0]  # Never fill from disconnected components.
                rows[p].append((*key, items[top].tolist(), values[top].tolist()))
        del state, scores, query
        processed += batch.height
        # Python lists of half a million top-500 results exceed Kaggle host memory.
        if processed % 4096 < batch.height or processed == requests.height:
            for p, values in rows.items():
                chunks[p].append(pl.DataFrame(values, schema=SCHEMA, orient="row"))
                values.clear()
            if requests.height >= 10000:
                print("PageRank", processed, "/", requests.height, flush=True)
    return {p: pl.concat(data) for p, data in chunks.items()}


@torch.inference_mode()
def recommend(
    events,
    requests,
    contacts,
    *,
    cutoff,
    half_life_days=2.0,
    restart=0.35,
    anchor_weight=0.35,
    steps=20,
    batch_size=64,
    device="cpu",
    penalties=(0.0,),
    k=MAX_K,
    timings=None,
):
    """Return per-anchor rankings keyed by popularity exponent, sharing one walk.

    Pass a lazy history window and all prior contacts. Each edge sums decayed
    events for one buyer and listing. Restart mass is split between the anchor
    and the buyer's normalized edge weights. Exponent zero gives plain PPR.
    """
    if not 0 < restart <= 1 or not 0 <= anchor_weight <= 1:
        raise ValueError("Expected restart in (0, 1] and anchor_weight in [0, 1]")
    if min(steps, batch_size, k) < 1 or k > MAX_K:
        raise ValueError("Expected positive steps, batch_size and k <= MAX_K")
    if not penalties or any(p < 0 or not np.isfinite(p) for p in penalties):
        raise ValueError("Provide nonnegative finite popularity exponents")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA PageRank requested but CUDA is unavailable")
    started = perf_counter()
    blocked = dict(contacts.group_by("user_id").agg("item_id").iter_rows())
    output = {p: [] for p in penalties}
    parts = {}
    if requests.height:
        categories = requests["catalog_cat"].unique()
        edges = (
            weighted_events(events, cutoff, half_life_days)
            .filter(pl.col("catalog_cat").is_in(categories.implode()))
            .group_by("catalog_cat", "user_id", "item_id")
            .agg(pl.col("weight").sum())
            .collect(engine="streaming")
        )
        parts = edges.partition_by("catalog_cat", as_dict=True, include_key=False)
        del edges
    built = perf_counter()
    for key, batch in requests.group_by("catalog_cat"):
        if key not in parts:
            raise ValueError("Missing history for requested category")
        results = _category(
            parts.pop(key),
            batch,
            blocked,
            device=device,
            restart=restart,
            anchor_weight=anchor_weight,
            steps=steps,
            batch_size=batch_size,
            penalties=output.keys(),
            k=k,
        )
        for p, frames in output.items():
            frames.append(results[p])
    ranked = {
        p: pl.concat(frames).sort(QUERY) if frames else pl.DataFrame(schema=SCHEMA)
        for p, frames in output.items()
    }
    if timings is not None:
        timings.update(
            graph_seconds=built - started, inference_seconds=perf_counter() - built
        )
    return ranked
