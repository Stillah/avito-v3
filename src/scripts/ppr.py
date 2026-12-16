"""Rolling evaluation of raw and popularity-adjusted Personalized PageRank."""

import argparse
from pathlib import Path
from time import perf_counter

import polars as pl

from src import evaluate as ev
from src.candgen.ppr import QUERY, recommend
from src.metrics import CUTOFFS


def compare(seeds, ranked, baseline, truth):
    """Compare the union and a fixed 80/20 allocation with the saved DCNv2 lists."""
    labels = truth.group_by(ev.GROUP).agg(labels=pl.col("item_id"))
    rows = seeds.select(QUERY)
    for name, frame in (("ppr", ranked), ("dcn", baseline)):
        rows = rows.join(frame.select(*QUERY, pl.col("ids").alias(name)), on=QUERY,
                         how="left", validate="1:1")
        if frame.height != seeds.height or rows[name].null_count():
            raise ValueError(f"Missing or extra {name} requests")
    rows = rows.join(labels, on=ev.GROUP, how="left")
    results = []
    for anchor, ppr, dcn, targets in rows.select("anchor_item_id", "ppr", "dcn", "labels").iter_rows():
        relevant = set(targets or []) - {anchor}
        if not relevant:
            continue
        if anchor in dcn or anchor in ppr:
            raise ValueError("Found anchor in ranked results")
        record = {}
        for k in CUTOFFS:
            old, new = set(dcn[:k]), set(ppr[:k])
            # Deduplicate in rank order and backfill from DCN when PPR is short.
            mixed = list(dict.fromkeys([*dcn[:4*k//5], *ppr, *dcn]))[:k]
            record[f"dcn_{k}"] = len(relevant & old) / len(relevant)
            record[f"union_{k}"] = len(relevant & (old | new)) / len(relevant)
            record[f"increment_{k}"] = len(relevant & (new - old)) / len(relevant)
            record[f"union_size_{k}"] = len(old | new)
            record[f"fixed_budget_{k}"] = len(relevant.intersection(mixed)) / len(relevant)
        results.append(record)
    return pl.DataFrame(results).mean().row(0, named=True) if results else {}


def experiment(args):
    if not -28 <= args.start_day - args.history_days < args.start_day <= args.end_day < 0:
        raise ValueError("Expected complete history windows and negative evaluation days")
    params = dict(half_life_days=args.half_life_days, restart=args.restart,
                  anchor_weight=args.anchor_weight, steps=args.steps,
                  batch_size=args.batch_size, device=args.device)
    names = {0.0: "raw", 0.5: "adjusted"}
    reports = {name: [] for name in names.values()}
    comparisons = []
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    for day in range(args.start_day, args.end_day + 1):
        seeds, window, past, groups, contacts = ev.fold_inputs(
            args.cache, day, args.limit, args.history_days)
        timings = {}
        predictions = recommend(window, seeds, contacts, cutoff=day * ev.DAY,
                                penalties=tuple(names), timings=timings, **params)
        history = ev.history_lists(ev.eligible_views(past, groups, contacts))
        truth = ev.eligible_views(ev.views(args.cache, day), groups, contacts)
        if args.baseline:
            baseline = pl.read_parquet(args.baseline / f"combined_day{day}.parquet")
        for penalty, ranked in predictions.items():
            name = names[penalty]
            ev.validate(ranked.select(*QUERY, "ids"), window, contacts)
            if ranked.height != seeds.height or ranked.filter(
                    pl.col("ids").list.contains(pl.col("anchor_item_id"))).height:
                raise ValueError("Missing request or anchor in results")
            ranked.write_parquet(args.output / f"{name}_day{day}.parquet")
            result = ev.score(seeds, ranked, truth, history)
            reports[name].append(dict(day=day, **result, **timings))
            if args.baseline:
                comparison = compare(seeds, ranked, baseline, truth)
                if comparison:
                    comparisons.append(dict(day=day, model=name, **comparison))
            print(day, name, result["scored"], result["ndcg_at_10"],
                  result["recall_at_100"], timings, flush=True)
    seconds = perf_counter() - start
    for penalty, name in names.items():
        ev.write_report(args.output / name, reports[name], f"ppr_{name}",
                        dict(params, popularity_exponent=penalty),
                        args.history_days, args.limit, seconds)
    if comparisons:
        pl.DataFrame(comparisons).write_csv(args.output / "comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Partitioned evaluation cache")
    parser.add_argument("--baseline", type=Path, help="Directory with saved combined_day*.parquet")
    parser.add_argument("--output", type=Path, default=Path("evaluation/ppr"))
    parser.add_argument("--start-day", type=int, default=-5)
    parser.add_argument("--end-day", type=int, default=-1)
    parser.add_argument("--history-days", type=int, default=7)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--half-life-days", type=float, default=2.0)
    parser.add_argument("--restart", type=float, default=0.35)
    parser.add_argument("--anchor-weight", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()
