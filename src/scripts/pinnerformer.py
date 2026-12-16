"""Train and evaluate the Avito adaptation of PinnerFormer on independent future days."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from src import evaluate as ev
from src.candgen.pinner_data import (
    GEO, FrozenVectors, Inventory, boundaries, load_catalog, sample_actions, sequences,
)
from src.candgen.pinnerformer import PinnerFormer, dense_loss
from src.metrics import MAX_K


def event_tensor(frame, device):
    return torch.as_tensor(frame.select("idx", "kind", "ts").to_numpy().copy(), device=device)


def gather_history(events, starts, lengths, size):
    """Right pad with the last valid event so no other buyer's row is read."""
    offset = torch.arange(size, device=events.device)
    return events[starts[:, None] + torch.minimum(offset, lengths[:, None] - 1)]


def batches(samples, batch_size, rng):
    """Bucket by microcategory and length, then shuffle complete batches."""
    bucket = np.ceil(np.log2(samples.lengths)).astype(int)
    cats = samples.categories
    order = np.lexsort((rng.random(len(cats)), bucket, cats))
    cuts = np.flatnonzero((np.diff(cats[order]) != 0) | (np.diff(bucket[order]) != 0)) + 1
    result = []
    for group in np.split(order, cuts):
        for i in range(0, len(group), batch_size):
            ix = group[i:i + batch_size]
            result.append((int(cats[ix[0]]), int(samples.lengths[ix].max()), ix))
    rng.shuffle(result)
    return result


def sampling_correction(frame, bank, batch_size, n_random, device):
    """Estimate category-conditional draw counts from historical view frequencies."""
    freq = np.bincount(frame.filter(pl.col("kind") == 0)["idx"].to_numpy(),
                       minlength=len(bank.ids)).astype(np.float32)
    for start, end in bank.ranges.values():
        counts = freq[start:end]
        counts *= batch_size / max(1.0, float(counts.sum()))
        counts += n_random / len(counts)
    return torch.as_tensor(np.log(freq), device=device)


def fit(args, bank, frame, cardinalities, device):
    config = dict(cardinalities=cardinalities, vector_dim=bank.vectors.shape[1],
                  dim=args.dim, layers=args.layers, max_len=args.max_len)
    model = PinnerFormer(**config).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(args.seed)
    events = event_tensor(frame, device)
    correction = sampling_correction(frame, bank, args.batch_size, args.negatives, device)
    logs = []
    for epoch in range(args.epochs):
        tick = perf_counter()
        samples = sample_actions(frame, args.start_day * 86400, args.max_len, args.positions, rng,
                                 daily_windows=args.shared_start_day is not None)
        plan = batches(samples, args.batch_size, rng)
        packed = np.column_stack([samples.starts, samples.lengths, samples.positions, samples.targets])
        training = torch.as_tensor(packed, device=device)
        total = torch.zeros((), device=device)
        n = 0
        model.train()
        for category, size, ix in plan:
            subset = training[torch.as_tensor(ix, device=device)]
            pos, labels = subset[:, 2:].chunk(2, dim=1)
            history = gather_history(events, subset[:, 0], subset[:, 1], size)
            a, b = bank.ranges[category]
            random_ids = torch.randint(a, b, (args.negatives,), device=device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = dense_loss(model, bank, history, pos, labels, random_ids, correction)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            total += loss.detach() * len(ix)
            n += len(ix)
        mean = float(total.item() / n)
        if not np.isfinite(mean):
            raise RuntimeError("Non-finite training loss")
        log = dict(epoch=epoch + 1, loss=mean, windows=n, steps=len(plan),
                   supervised_positions=int((samples.targets >= 0).sum()),
                   seconds=round(perf_counter() - tick, 3))
        logs.append(log)
        print(log, flush=True)
        torch.save(dict(config=config, state_dict=model.state_dict(), epoch=epoch + 1),
                   args.output / "pinnerformer.pt")
        del plan, samples, training, packed
    return model.eval(), logs


@torch.inference_mode()
def recommend(model, bank, frame, contacts, device):
    """Exact cosine search in each category with blocked listings removed before top K."""
    bounds = boundaries(frame)
    start = np.maximum(bounds[:-1], bounds[1:] - model.max_len)
    lengths = bounds[1:] - start
    groups = frame[bounds[:-1]].select(ev.GROUP)
    events = event_tensor(frame, device)
    queries = []
    for i in range(0, len(start), 256):
        lens = torch.as_tensor(lengths[i:i+256], device=device)
        offsets = torch.as_tensor(start[i:i+256], device=device)
        seq = gather_history(events, offsets, lens, model.max_len)
        queries.append(model(bank, seq, lens[:, None] - 1).squeeze(1))
    vectors = torch.cat(queries)
    excluded = dict(contacts.group_by("user_id").agg("item_id").iter_rows())
    rows = []
    for (cat,), sub in groups.with_row_index("row").group_by("catalog_cat"):
        left, right = bank.ranges[cat]
        ids = bank.ids[left:right]
        keys = torch.cat([model.item_vectors(bank, torch.arange(i, min(i + 65536, right), device=device))
                          for i in range(left, right, 65536)])
        for batch in sub.iter_slices(64):
            ix = torch.as_tensor(batch["row"].to_numpy().astype(np.int64), device=device)
            logits = vectors[ix] @ keys.T
            buyers = batch["user_id"].to_list()
            for row, uid in enumerate(buyers):
                if uid in excluded:
                    banned = np.array(excluded[uid], dtype=np.int32)
                    indices = np.searchsorted(ids, banned).clip(max=len(ids) - 1)
                    logits[row, indices[ids[indices] == banned]] = -torch.inf
            scores, indices = logits.topk(min(MAX_K + 1, len(ids)), dim=1)
            for uid, items, values in zip(buyers, indices.cpu().numpy(), scores.cpu().numpy()):
                valid = np.isfinite(values)
                rows.append((uid, cat, ids[items[valid]].tolist(), values[valid].tolist()))
        del keys
    schema = {"user_id": pl.Int32, "catalog_cat": pl.Int32,
              "ids": pl.List(pl.Int32), "scores": pl.List(pl.Float32)}
    return pl.DataFrame(rows, orient="row", schema=schema)


def compare_hybrid(seeds, ranked, hybrid, truth, frozen=None):
    """Measure overlap and incremental coverage without changing the existing ranker."""
    annotated = (seeds.join(ranked.select(*ev.GROUP, "ids"), on=ev.GROUP, how="left")
                 .join(hybrid.rename({"ids": "hybrid"}), on=[*ev.GROUP, "anchor_item_id"], how="left")
                 .join(truth.group_by(ev.GROUP).agg(labels=pl.col("item_id")), on=ev.GROUP, how="left"))
    if annotated.height != seeds.height or annotated["hybrid"].null_count():
        raise ValueError("Hybrid predictions must cover precisely these sampled requests")
    if frozen is not None:
        items = truth["item_id"].unique().to_numpy()
        ix = np.searchsorted(frozen.ids, items).clip(max=len(frozen.ids) - 1)
        known = set(items[frozen.ids[ix] == items].tolist())
    records = []
    for anchor, ids, base, labels in annotated.select("anchor_item_id", "ids", "hybrid", "labels").iter_rows():
        relevant = set(labels or []) - {anchor}
        if not relevant:
            continue
        pf = [i for i in (ids or []) if i != anchor][:MAX_K]
        row = {}
        if frozen is not None:
            warm = relevant & known
            cold = relevant - known
            hits = set(pf) & relevant
            row["positive_coverage"] = len(warm) / len(relevant)
            row["pf_warm"] = len(hits & warm) / len(warm) if warm else None
            row["pf_cold"] = len(hits & cold) / len(cold) if cold else None
        for k in (100, 500):
            old = set(base[:k])
            new = set(pf[:k])
            row[f"hybrid_{k}"] = len(old & relevant) / len(relevant)
            row[f"combined_{k}"] = len((old | new) & relevant) / len(relevant)
            row[f"increment_{k}"] = len((new - old) & relevant) / len(relevant)
            row[f"union_size_{k}"] = len(old | new)
            mixed = list(dict.fromkeys([*base[:4*k//5], *pf, *base]))[:k]
            row[f"fixed_budget_{k}"] = len(set(mixed) & relevant) / len(relevant)
        records.append(row)
    return pl.DataFrame(records, infer_schema_length=None).mean().row(0, named=True) if records else {}


def experiment(args):
    if not -28 <= args.start_day - 7 < args.start_day <= args.end_day < 0:
        raise ValueError("Expected at least seven complete training days before evaluation")
    if min(args.epochs, args.batch_size, args.max_len, args.negatives, args.positions,
           args.layers, args.dim) < 1 or args.limit < 0:
        raise ValueError("Invalid model parameters")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    shared = args.shared_start_day is not None
    train_start = args.shared_start_day if shared else args.start_day - 7
    if not -28 <= train_start <= args.start_day - 7:
        raise ValueError("Training must start on or after -28 and cover at least seven days")
    frozen = FrozenVectors(args.vectors, train_start, shared_end=args.start_day if shared else None)
    catalog = load_catalog(args.data / "catalog.parquet")
    cardinalities = [int(catalog[f"code_{name}"].max()) + 1 for name in GEO]
    window = pl.concat([ev.events(args.cache, d) for d in range(train_start, args.start_day)])
    contacts = (pl.scan_parquet(args.cache / "contacts.parquet")
                .filter(pl.col("first_message") < args.start_day * ev.DAY))
    bank = Inventory(window, catalog, frozen, device)
    frame = sequences(window, bank, contacts=contacts)
    params = {key: val for key, val in vars(args).items() if not isinstance(val, Path)}
    params["pretraining"] = frozen.info
    params["training_start_day"] = train_start
    params["training_end_day_exclusive"] = args.start_day
    params["daily_windows"] = shared
    params["training_events"] = len(frame)
    params["training_items"] = len(bank.ids)
    params["device_name"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(params, flush=True)
    tick = perf_counter()
    model, logs = fit(args, bank, frame, cardinalities, device)
    params["training_seconds"] = round(perf_counter() - tick, 3)
    params["training_log"] = logs
    del bank, frame
    rows, comparison = [], []
    for day in range(args.start_day, args.end_day + 1):
        tick = perf_counter()
        seeds, window, past, groups, blocked = ev.fold_inputs(args.cache, day, args.limit, 7)
        bank = Inventory(window, catalog, frozen, device)
        frame = sequences(window, bank, groups=groups)
        ranked = recommend(model, bank, frame, blocked, device)
        inference = perf_counter() - tick
        if ranked.height != groups.height or groups.join(ranked, on=ev.GROUP, how="anti").height:
            raise ValueError("Missing buyer/category query")
        ev.validate(ranked.drop("scores"), window, blocked)
        ranked.write_parquet(args.output / f"pinner_{day}.parquet")
        history = ev.history_lists(ev.eligible_views(past, groups, blocked))
        truth = ev.eligible_views(ev.views(args.cache, day), groups, blocked)
        row = dict(day=day, **ev.score(seeds, ranked, truth, history),
                   inference_seconds=round(inference, 3), inventory=len(bank.ids),
                   vector_coverage=bank.known.float().mean().item())
        rows.append(row)
        print(row, flush=True)
        if args.hybrid:
            hybrid = pl.read_parquet(args.hybrid / f"hybrid_500_day{day}.parquet")
            comparison.append(dict(day=day, **compare_hybrid(seeds, ranked, hybrid, truth, frozen)))
        del bank, frame
    if comparison:
        df = pl.DataFrame(comparison)
        df.write_csv(args.output / "hybrid.csv")
        summary = df.drop("day").mean().row(0, named=True)
        (args.output / "hybrid.json").write_text(json.dumps(summary, indent=2))
        print(summary, flush=True)
    ev.write_report(args.output, rows, "PinnerFormer", params, 7, args.limit, perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--hybrid", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shared-start-day", type=int,
                        help="Train on daily windows starting this day. Item2Vec dates must "
                             "match exactly, ending before the first evaluation day.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--negatives", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-day", type=int, default=-5)
    parser.add_argument("--end-day", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    if args.output is None:
        name = "pinnerformer_shared" if args.shared_start_day is not None else "pinnerformer"
        args.output = Path("evaluation") / name
    experiment(args)
