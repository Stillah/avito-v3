"""Learn a personalized candidate mixture from historical lists with DCNv2."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from src import evaluate as ev
from src.candgen.retrieval_data import IDS, LABELS
from src.metrics import IDEAL
from src.ranking.blend import single
from src.ranking.features import QUERY


class Mixture(nn.Module):
    """Cross layers share the input with a deep branch. Heads predict per-hit utility."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.cross = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.deep = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
        self.head = nn.Linear(width + 64, 2)

    def forward(self, x):
        base = ((x - self.center) / self.scale).clamp(-6, 6)
        cross = base
        for layer in self.cross:
            cross = cross + base * layer(cross)
        return self.head(torch.cat([cross, self.deep(base)], dim=1))


def utility(hit, n):
    """A hit contributes 1 / ideal DCG before position discount, or 1 / |truth| to recall."""
    ideal = torch.tensor(IDEAL, dtype=hit.dtype, device=hit.device)
    return torch.stack([hit / ideal[n.long().clamp(1, 10)], hit / n.clamp_min(1)], dim=1)


def metadata(root, days, train, columns=None):
    records = []
    for day in days:
        path = single(root, f"union_{day}.json")
        info = json.loads(path.read_text())
        if info["day"] != day or info["train"] != train or info["queries"] != 5000:
            raise ValueError(f"Inconsistent split at day {day}")
        if not train and info["union_rows"] != info["rows"]:
            raise ValueError("Sampled evaluation pool")
        if columns is None:
            columns = info["columns"]
        if columns != info["columns"] or set(columns).intersection(IDS + LABELS):
            raise ValueError("Inconsistent or unsafe feature schema")
        records.append((path.parent, info))
    return records, columns


def dense(frame, device):
    return torch.from_numpy(frame.to_numpy(order="c", writable=True)).to(device)


def fit(records, columns, epochs, device, seed):
    torch.manual_seed(seed)
    rows = sum(meta["rows"] for _, meta in records)
    x = torch.empty((rows, len(columns)), device=device)
    target = torch.empty((rows, 2), device=device)
    weight = torch.empty((rows, 1), device=device)
    offset = 0
    for path, meta in records:
        for file in meta["files"]:
            frame = pl.read_parquet(path / file, columns=columns + LABELS)
            section = slice(offset, offset + frame.height)
            x[section] = dense(frame.select(columns), device)
            labels = dense(frame.select(pl.col(LABELS).cast(pl.Float32)), device)
            target[section] = utility(labels[:, 0], labels[:, 1])
            weight[section] = labels[:, 2:3]
            offset += frame.height
    if offset != rows or not torch.isfinite(x).all():
        raise ValueError("Invalid training rows")
    model = Mixture(len(columns)).to(device)
    std, avg = torch.std_mean(x[::max(1, rows // 500000)], dim=0)
    model.center.copy_(avg)
    model.scale.copy_(std.clamp_min(0.025))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    positive_weight = torch.tensor([24., 32.], device=device)
    batch = 8192
    for epoch in range(epochs):
        if epoch == epochs - 1:
            optimizer.param_groups[0]["lr"] *= 0.3
        total = torch.zeros((), device=device)
        for indices in torch.randperm(rows, device=device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[indices])
            loss = F.binary_cross_entropy_with_logits(prediction, target[indices],
                                                       weight=weight[indices], pos_weight=positive_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.detach() * len(indices)
        print(epoch, (total / rows).item(), flush=True)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite loss")
    return model.eval()


def top_lists(scores):
    """Generate 500 for diagnostics and order the best 100 by predicted DCG contribution."""
    tail = (scores.sort(["query", "recall", "item_id"], descending=[False, True, False])
            .group_by("query", maintain_order=True).head(500))
    retrieved = tail.group_by(QUERY).agg(ids=pl.col("item_id"))
    top = tail.group_by("query", maintain_order=True).head(100)
    ordered = (top.sort(["gain", "item_id"], descending=[True, False])
               .group_by(QUERY).agg(ids=pl.col("item_id")))
    if not (retrieved.select(*QUERY, pl.col("ids").list.head(100).list.sort()).sort(QUERY)
            .equals(ordered.select(*QUERY, pl.col("ids").list.sort()).sort(QUERY))):
        raise ValueError("Ordering changed the retrieved top 100")
    return retrieved, ordered


@torch.inference_mode()
def predict(model, root, meta, columns, device):
    output = []
    for name in meta["files"]:
        data = pl.read_parquet(root / name, columns=IDS + columns)
        x = dense(data.select(columns), device)
        preds = torch.cat([model(batch) for batch in x.split(65536)]).cpu().numpy()
        if not np.isfinite(preds).all():
            raise ValueError("Non-finite retrieval scores")
        scores = data.select(IDS).with_columns(gain=pl.Series(preds[:, 0]), recall=pl.Series(preds[:, 1]))
        output.append(top_lists(scores))
    return [pl.concat(part) for part in zip(*output)]


def run(inputs, data, train_days, test_days, device, output, epochs, seed):
    if (len(set(train_days + test_days)) != len(train_days + test_days)
            or max(train_days) >= min(test_days) or max(train_days) >= -5):
        raise ValueError("Every training day must precede all test days")
    start = perf_counter()
    train, columns = metadata(inputs, train_days, True)
    test, _ = metadata(inputs, test_days, False, columns)
    output.mkdir(exist_ok=True, parents=True)
    params = dict(train_days=train_days, test_days=test_days, columns=columns, epochs=epochs, seed=seed,
                  device=device, training_rows=sum(info["rows"] for _, info in train))
    model = fit(train, columns, epochs, device, seed)
    torch.save(dict(state=model.state_dict(), params=params), output / "mixture.pt")
    params["training_seconds"] = perf_counter() - start
    results = defaultdict(list)
    catalog = pl.scan_parquet(data / "catalog.parquet").select("item_id", catalog_cat="microcat_id")
    for path, info in test:
        day = info["day"]
        retrieved, ordered = predict(model, path, info, columns, device)
        seeds, truth, history, contacts = (pl.read_parquet(path / f"union_{name}_{day}.parquet")
                                           for name in ("seeds", "truth", "history", "contacts"))
        if (retrieved.height != seeds.height or seeds.join(retrieved, on=QUERY, how="anti").height or
                retrieved.filter(pl.col("ids").list.contains(pl.col("anchor_item_id"))).height):
            raise ValueError("Invalid retrieval coverage")
        ev.validate(retrieved, catalog, contacts)
        for name, scores in info["sources"].items():
            results[name].append(dict(day=day, **scores))
        for name, predictions in (("retrieval", retrieved), ("ordered", ordered)):
            scores = ev.score(seeds, predictions, truth, history)
            predictions.write_parquet(output / f"{name}_{day}.parquet")
            results[name].append(dict(day=day, **scores))
            print(day, name, scores["ndcg_at_10"], scores["recall_at_100"], flush=True)
    elapsed = perf_counter() - start
    for name, rows in results.items():
        ev.write_report(output / name, rows, name, params, 7, 5000, elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-days", nargs="+", type=int, required=True)
    parser.add_argument("--test-days", nargs="+", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("evaluation/mixture"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    run(**vars(parser.parse_args()))
