"""Score repeat candidates jointly with a Transformer over the buyer's distinct listings."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from src import evaluate as ev
from src.candgen.revisit_data import MAX_LEN
from src.metrics import IDEAL
from src.ranking.blend import single
from src.ranking.features import QUERY


class Revisit(nn.Module):
    def __init__(self, n_features, width=64):
        super().__init__()
        self.register_buffer("center", torch.zeros(n_features))
        self.register_buffer("scale", torch.ones(n_features))
        self.project = nn.Linear(n_features, width)
        self.position = nn.Embedding(MAX_LEN, width)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, 128, dropout=0.05, activation="gelu",
                                       batch_first=True, norm_first=True) for _ in range(2)
        ])
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, mask):
        # All tokens in a list precede the cutoff. Attention between them is bidirectional.
        x = ((x - self.center) / self.scale).clamp(-6, 6)
        h = self.project(x) + 0.05 * self.position(torch.arange(x.shape[1], device=x.device))
        for layer in self.blocks:
            h = layer(h, src_key_padding_mask=~mask)
        return self.score(h).squeeze(-1)


def load_frame(root, day, train, columns=None):
    path = single(root, f"repeat_{day}.json")
    meta = json.loads(path.read_text())
    if meta["day"] != day or meta["train"] != train:
        raise ValueError("Wrong repeat split")
    # First-generation files computed positions after subsetting categories.
    # Exclude them on both sides so training labels cannot affect any input.
    obsolete = {"session_width", "session_start", "session_end", "session_end_flag", "session_share"}
    meta["columns"] = [col for col in meta["columns"] if col not in obsolete]
    if columns is not None and columns != meta["columns"]:
        raise ValueError("Feature mismatch")
    if set(meta["columns"]).intersection({"user_id", "item_id", "hit", "targets", "anchors"}):
        raise ValueError("Labels or identifiers in features")
    if not train and meta["requests"] != 5000:
        raise ValueError("Unexpected evaluation sample")
    frame = pl.read_parquet(path.with_suffix(".parquet"))
    if frame.height != meta["rows"]:
        raise ValueError("Incomplete frame")
    return frame, meta, path.parent


def boundaries(frame):
    ranks = frame["rank"].to_numpy()
    first = np.flatnonzero(ranks == 1)
    lengths = np.diff(np.r_[first, len(ranks)])
    if (first.size == 0 or lengths.max() > MAX_LEN or lengths.sum() != len(ranks)
            or not np.array_equal(np.repeat(first, lengths) + ranks, np.arange(1, len(ranks)+1))):
        raise ValueError("Bad listing history boundaries")
    return torch.from_numpy(np.column_stack((first, lengths)))


def batches(x, bounds, size, shuffle):
    positions = torch.arange(MAX_LEN, device=x.device)
    if shuffle:
        bounds = bounds[torch.randperm(bounds.shape[0], device=x.device)]
    for rows in bounds.split(size):
        start, length = rows[:, :1], rows[:, 1:]
        mask = positions < length
        indices = start + positions * mask
        yield x[indices].float(), mask


def fit(inputs, days, device, epochs, seed):
    torch.manual_seed(seed)
    records, ranges = [], []
    offset, columns, requests = 0, None, 0
    for day in days:
        frame, meta, _ = load_frame(inputs, day, True, columns)
        columns = meta["columns"]
        requests += meta["requests"]
        bounds = boundaries(frame)
        bounds[:, 0] += offset
        ranges.append(bounds)
        offset += frame.height
        array = frame.select(pl.col(columns + ["hit", "targets", "anchors"]).cast(pl.Float32))
        records.append(torch.from_numpy(array.to_numpy(order="c", writable=True)).to(device, torch.float16))
        del array, frame
        print("Loaded", day, offset, flush=True)
    x = torch.cat(records)
    del records
    bounds = torch.cat(ranges).to(device)
    model = Revisit(len(columns)).to(device)
    std, avg = torch.std_mean(x[::max(1, offset // 250000), :-3].float(), dim=0)
    model.center.copy_(avg)
    model.scale.copy_(std.clamp_min(0.03))
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=epochs * math.ceil(len(bounds) / 512), eta_min=0.0001)
    ideal = torch.tensor(IDEAL, device=device)
    pos_weight = torch.tensor(12., device=device)
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        model.train()
        for batch, valid in batches(x, bounds, 512, True):
            hit, targets, anchors = batch[:, :, -3:].unbind(-1)
            # Each positive is more valuable on lists with a short ideal ranking.
            target = hit / ideal[targets.long().clamp(1, 10)]
            weight = valid * anchors.clamp(1, 40).sqrt()
            optim.zero_grad(set_to_none=True)
            logits = model(batch[:, :, :-3], valid)
            loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight,
                                                       pos_weight=pos_weight, reduction="sum") / weight.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optim.step()
            schedule.step()
            total += loss.detach()
        print("Epoch", epoch + 1, total.item(), flush=True)
        if not torch.isfinite(total):
            raise FloatingPointError("Invalid repeat model loss")
    return model.eval(), dict(rows=offset, groups=len(bounds), requests=requests, columns=columns)


@torch.inference_mode()
def predict(model, frame, columns, device):
    x = torch.from_numpy(frame.select(columns).to_numpy(order="c", writable=True)).to(device)
    segments = boundaries(frame).to(device)
    scores = torch.cat([model(batch, mask)[mask] for batch, mask in batches(x, segments, 512, False)])
    if not torch.isfinite(scores).all() or len(scores) != frame.height:
        raise ValueError("Invalid repeat scores")
    return (frame.select(*ev.GROUP, "item_id").with_columns(score=pl.Series(scores.cpu().numpy()))
            .sort(["score", "item_id"], descending=[True, False])
            .group_by(ev.GROUP).agg(ids=pl.col("item_id"), scores=pl.col("score")))


def combine(base, repeats):
    """Replace repeat slots in rank order, retaining the base generator's discovery slots."""
    rows = base.join(repeats.select(*ev.GROUP, history="ids"), on=ev.GROUP, how="left")
    fused = []
    for user, cat, anchor, items, history in rows.select(*QUERY, "ids", "history").iter_rows():
        known = [item for item in (history or []) if item != anchor]
        prior = set(known)
        candidates = iter(known)
        ordered = [next(candidates) if item in prior else item for item in items]
        fused.append((user, cat, anchor, ordered))
    return pl.DataFrame(fused, schema=base.select(*QUERY, "ids").schema, orient="row")


def run(inputs, data, output, train_days, test_days, epochs, device, seed):
    if max(train_days) >= min(test_days) or max(train_days) >= -5 or len(set(train_days)) != len(train_days):
        raise ValueError("Every training fold must be distinct and earlier than evaluation")
    start = perf_counter()
    model, params = fit(inputs, train_days, device, epochs, seed)
    params.update(training_seconds=perf_counter() - start, train_days=train_days, test_days=test_days,
                  epochs=epochs, seed=seed, device=device)
    output.mkdir(exist_ok=True, parents=True)
    torch.save(dict(state=model.state_dict(), params=params), output / "revisit.pt")
    reports = defaultdict(list)
    catalog = pl.scan_parquet(data / "catalog.parquet").select("item_id", catalog_cat="microcat_id")
    for day in test_days:
        frame, _, folder = load_frame(inputs, day, False, params["columns"])
        seeds, truth, history, blocked = (pl.read_parquet(folder / f"repeat_{name}_{day}.parquet")
                                           for name in ("seeds", "truth", "history", "blocked"))
        repeats = predict(model, frame, params["columns"], device)
        ev.validate(repeats, catalog, blocked)
        repeats.write_parquet(output / f"repeat_scores_{day}.parquet")
        reports["repeat"].append(dict(day=day, **ev.score(seeds, repeats, truth, history)))
        for name, file in (("dcn", f"reranked_day{day}.parquet"), ("mixture", f"ordered_{day}.parquet")):
            base = pl.read_parquet(single(inputs, file)).select(*QUERY, "ids")
            if base.height != seeds.height or seeds.join(base, on=QUERY, how="anti").height:
                raise ValueError("Inconsistent base requests")
            fused = combine(base, repeats)
            ev.validate(fused, catalog, blocked)
            if fused.filter(pl.col("ids").list.contains(pl.col("anchor_item_id"))).height:
                raise ValueError("Anchor returned")
            fused.write_parquet(output / f"{name}_repeat_{day}.parquet")
            for variant, ranked in ((name, base), (name + "_repeat", fused)):
                reports[variant].append(dict(day=day, **ev.score(seeds, ranked, truth, history)))
        print(day, {k: round(v[-1]["ndcg_at_10"], 6) for k, v in reports.items()}, flush=True)
    elapsed = perf_counter() - start
    for name, days in reports.items():
        ev.write_report(output / name, days, name, params, 7, 5000, elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("evaluation/revisit"))
    parser.add_argument("--train-days", type=int, nargs="+", required=True)
    parser.add_argument("--test-days", type=int, nargs="+", default=list(range(-5, 0)))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    run(**vars(parser.parse_args()))
