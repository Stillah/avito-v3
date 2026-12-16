"""Score the full candidate pool using peer paths and within-request preferences."""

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
from src.candgen import learned, peers
from src.candgen.retrieval_data import IDS, LABELS
from src.ranking.blend import single
from src.ranking.features import QUERY

c = pl.col
PEER_KEY = ["user_id", "catalog_cat", "item_id"]


def context(frame):
    # Only compute relative features over the first 40 history positions. All
    # those rows are retained before negative sampling in the older train files.
    head = (frame.filter(c("revisit_rank") >= np.float32(0.6))
            .sort(["query", "revisit_rank"], descending=[False, True]))
    saved = c("has_favorite") > 0
    within = head.select(
        "query", "item_id",
        saved_order=saved.cast(pl.UInt32).cum_sum().over("query").cast(pl.Float32) * saved,
        latest_saved=(c("last_save_age") == c("last_save_age").filter(saved).min().over("query")) & saved,
        dwell_diff=c("dwell_max") - c("dwell_max").mean().over("query"),
        relative_interest=c("past_views") - c("past_views").max().over("query"),
        earlier_saves=(saved & (c("past_days") > 0.2)).sum().over("query"),
    )
    stats = head.group_by("query").agg(
        saved_count=saved.sum(), session_dwell=c("dwell_max").median(),
        save_age=c("last_save_age").filter(saved).min(), many_visits=(c("past_days") > 0.2).mean(),
        active_region=c("same_region").mean(), saved_share=saved.mean())
    return (frame.join(within, on=["query", "item_id"], how="left", maintain_order="left")
            .join(stats, on="query", how="left", maintain_order="left"))


def features(path, signals, original, train):
    data = pl.read_parquet(path, columns=IDS + original + (LABELS if train else []))
    frame = context(data)
    for keys, values in signals:
        frame = frame.join(values, on=keys, how="left", maintain_order="left", validate="m:1")
    cols = [k for k in frame.columns if k not in IDS + LABELS]
    if frame.height != data.height:
        raise ValueError("Peer features changed candidate count")
    return frame.with_columns(c(cols).cast(pl.Float32).fill_null(0.0)), cols


def read_signals(inputs, day, habits):
    paths = (pl.read_parquet(single(inputs, f"peers_{day}.parquet"))
            .with_columns(peer_rank=(20 / (20 + c("item_id").cum_count().over(ev.GROUP))).cast(pl.Float32)))
    signals = [(PEER_KEY, paths)]
    if habits:
        for keys, name in ((ev.GROUP, "users"), (ev.PAIR, "items")):
            signals.append((keys, pl.read_parquet(single(inputs, f"habit_{name}_{day}.parquet"))))
    return signals


class Model(nn.Module):
    """DCNv2 with separate heads for recall, expected gain and within-list ordering."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.cross = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.deep = nn.Sequential(nn.Linear(width, 192), nn.SiLU(), nn.Dropout(0.1),
                                  nn.Linear(192, 96), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(width + 96, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, x):
        base = ((x - self.center) / self.scale).clamp(-5, 5)
        crossed = base
        for layer in self.cross:
            crossed = crossed + base * layer(crossed)
        return self.output(torch.cat([crossed, self.deep(base)], dim=1))


def list_loss(logits, utility, weight, groups, n):
    """Include inverse sampling probabilities in the softmax normalizer."""
    corrected = logits + weight.log()
    maxima = logits.new_full((n,), -torch.inf)
    maxima.scatter_reduce_(0, groups, corrected.detach(), "amax")
    shifted = (corrected - maxima[groups]).exp()
    z = logits.new_zeros(n).scatter_add_(0, groups, shifted)
    return ((maxima[groups] + z[groups].log() - logits) * utility).sum() / n


def fit(root, records, initial, epochs, device, seed, habits):
    torch.manual_seed(seed)
    rows = sum(info["rows"] for _, info in records)
    x, cols, bounds, offset = None, None, [], 0
    target = torch.empty((rows, 2), device=device)
    weight = torch.empty(rows, device=device)
    for folder, info in records:
        paths = read_signals(root, info["day"], habits)
        for file in info["files"]:
            frame, schema = features(folder / file, paths, initial, True)
            if x is None:
                cols = schema
                x = torch.empty((rows, len(cols)), device=device)
            if cols != schema:
                raise ValueError("Inconsistent feature schema")
            frame = frame.sort("query", "item_id")
            size = frame.group_by("query", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
            bounds.extend(offset + size.cumsum())
            section = slice(offset, offset + frame.height)
            x[section] = learned.dense(frame.select(cols), device)
            labels = learned.dense(frame.select(c(LABELS).cast(pl.Float32)), device)
            target[section] = learned.utility(labels[:, 0], labels[:, 1])
            weight[section] = labels[:, 2]
            offset += frame.height
        del paths, frame
        print("Training rows", info["day"], offset, flush=True)
    if offset != rows or not torch.isfinite(x).all():
        raise ValueError("Invalid training rows")
    std, avg = torch.std_mean(x[::max(1, rows // 250000)], dim=0)
    model = Model(x.shape[1]).to(device)
    model.center.copy_(avg)
    model.scale.copy_(std.clamp_min(0.025))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    batch = 48
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(bounds) / batch),
                                                          eta_min=0.00015)
    b = np.array([0, *bounds], dtype=np.int64)
    rng = np.random.default_rng(seed)
    positive = torch.tensor([24., 32.], device=device)
    for epoch in range(epochs):
        order = rng.permutation(len(bounds))
        total = torch.zeros((), device=device)
        for start in range(0, len(order), batch):
            requests = order[start:start + batch]
            lengths = b[requests+1] - b[requests]
            g = np.repeat(np.arange(len(requests)), lengths)
            ids = np.arange(g.size) + (b[requests] - lengths.cumsum() + lengths)[g]
            idx = torch.as_tensor(ids, device=device)
            groups = torch.as_tensor(g, device=device)
            opt.zero_grad(set_to_none=True)
            pred = model(x[idx])
            y, w = target[idx], weight[idx]
            bce = F.binary_cross_entropy_with_logits(pred[:, :2], y, weight=w[:, None], pos_weight=positive)
            order_loss = list_loss(pred[:, 2], y[:, 0], w, groups, len(requests))
            loss = bce + 0.075 * order_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
            schedule.step()
            total += loss.detach()
        if not torch.isfinite(total):
            raise FloatingPointError("Invalid training loss")
        print(epoch, total.item(), flush=True)
    return model.eval(), cols

STRATEGIES = ("recall", "gain", "list", "combined")


@torch.inference_mode()
def predict(inputs, test, meta, initial, model, cols, device, strategies, habits):
    paths = read_signals(inputs, meta["day"], habits)
    results = defaultdict(list)
    for file in meta["files"]:
        data, schema = features(test / file, paths, initial, False)
        if schema != cols:
            raise ValueError("Inconsistent evaluation data")
        x = learned.dense(data.select(cols), device)
        pred = torch.cat([model(batch) for batch in x.split(65536)]).cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite path scores")
        scores = data.select(IDS).with_columns(gain=pl.Series(pred[:, 0]), recall=pl.Series(pred[:, 1]),
                                               list=pl.Series(pred[:, 2]))
        scores = scores.with_columns(combined=(c("gain") + c("recall") + c("list")) / 3)
        pool = (scores.sort(["query", "recall", "item_id"], descending=[False, True, False])
                .group_by("query", maintain_order=True).head(500))
        head = pool.group_by("query", maintain_order=True).head(100)
        for name in strategies:
            if name == "recall":
                results[name].append(pool.group_by(QUERY).agg(ids=c("item_id")))
            else:
                ordered = head.sort([name, "item_id"], descending=[True, False])
                results[name].append(ordered.group_by(QUERY).agg(ids=c("item_id")))
        del data, x
    return {key: pl.concat(value) for key, value in results.items()}


def run(inputs, data, output, train_days, test_days, seed, epochs, device, strategies, habits=False):
    if (max(train_days) >= min(test_days) or max(train_days) >= -5 or
            len(set(train_days + test_days)) != len(train_days + test_days)):
        raise ValueError("Training and evaluation folds overlap")
    start = perf_counter()
    train, columns = learned.metadata(inputs, train_days, True)
    test, _ = learned.metadata(inputs, test_days, False, columns)
    output.mkdir(parents=True, exist_ok=True)
    model, cols = fit(inputs, train, columns, epochs, device, seed, habits)
    params = dict(habits=habits, epochs=epochs, seed=seed, device=device, train_days=train_days, test_days=test_days,
                  columns=cols, training_seconds=perf_counter()-start,
                  training_rows=sum(m["rows"] for _, m in train))
    torch.save(dict(state=model.state_dict(), params=params), output / "paths.pt")
    catalog = pl.scan_parquet(data / "catalog.parquet").select("item_id", catalog_cat="microcat_id")
    reports = defaultdict(list)
    for path, meta in test:
        day = meta["day"]
        variants = predict(inputs, path, meta, columns, model, cols, device, strategies, habits)
        seeds, truth, history, blocked = (pl.read_parquet(path / f"union_{k}_{day}.parquet")
                                          for k in ("seeds", "truth", "history", "contacts"))
        for name, ranks in variants.items():
            if (ranks.height != seeds.height or seeds.join(ranks, on=QUERY, how="anti").height or
                    ranks.filter(c("ids").list.contains(c("anchor_item_id"))).height):
                raise ValueError("Invalid sample or anchor in predictions")
            if name == "recall" or "recall" not in strategies:
                ev.validate(ranks, catalog, blocked)
            elif not (variants["recall"].select(*QUERY, c("ids").list.head(100).list.sort()).sort(QUERY)
                      .equals(ranks.select(*QUERY, c("ids").list.sort()).sort(QUERY))):
                raise ValueError("Top 100 membership changed")
            scores = ev.score(seeds, ranks, truth, history)
            reports[name].append(dict(day=day, **scores))
            ranks.write_parquet(output / f"path_{name}_{day}.parquet")
            print(day, name, scores["ndcg_at_10"], scores["recall_at_100"], flush=True)
    for name, results in reports.items():
        ev.write_report(output / name, results, name, params, 7, 5000, perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/paths"))
    parser.add_argument("--train-days", type=int, nargs="+", required=True)
    parser.add_argument("--test-days", type=int, nargs="+", required=True)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    parser.add_argument("--habits", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    run(**vars(parser.parse_args()))
