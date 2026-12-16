"""Generate and benchmark time-split candidates with an exact ALS score for the ranker."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import polars as pl

from src import evaluate as ev
from src.candgen import session
from src.candgen.als import recommend


def generate(
    cache,
    day,
    output,
    limit=5000,
    history_days=7,
    *,
    device="cpu",
    factors=64,
    seed=42,
    multi_source=False,
    first_day=-28,
    first_test=-5,
):
    if not first_day < day < 0:
        raise ValueError("Each target needs at least one prior day")
    depth = min(day - first_day, history_days)
    seeds, window, past, groups, contacts = ev.fold_inputs(cache, day, limit, depth)
    timings = {}
    output.mkdir(parents=True, exist_ok=True)
    extra = None
    if multi_source:
        start = perf_counter()
        history = ev.history_lists(ev.eligible_views(past, groups, contacts))
        sources = session.recommend(past, groups, contacts, history, day * ev.DAY)
        sources["recent"] = history.with_columns(
            pl.col("ids").list.head(session.SOURCE_K + 1)
        )
        extra = {}
        for source, frame in sources.items():
            frame.write_parquet(output / f"{source}_{day}.parquet")
            if source != "recent":
                for u, cat, ids in frame.select(*ev.GROUP, "ids").iter_rows():
                    extra.setdefault((u, cat), set()).update(ids)
        extra = {key: sorted(items) for key, items in extra.items()}
        timings["session_seconds"] = perf_counter() - start
    ranked = recommend(
        window,
        groups,
        contacts,
        cutoff=day * ev.DAY,
        return_scores=True,
        timings=timings,
        device=device,
        factors=factors,
        seed=seed,
        score_items=extra,
    )
    ev.validate(ranked.select(*ev.GROUP, "ids"), window, contacts)
    ranked.write_parquet(output / f"als_{day}.parquet")
    if multi_source:
        sources["als"] = ranked.select(*ev.GROUP, "ids")
        metrics = {}
        if day >= first_test:
            truth = ev.eligible_views(ev.views(cache, day), groups, contacts)
            for source, frame in sources.items():
                if source != "als":
                    ev.validate(frame.select(*ev.GROUP, "ids"), window, contacts)
                metrics[source] = ev.score(seeds, frame, truth, history)
        info = {
            "day": day,
            "history_days": depth,
            "seed": seed,
            "factors": factors,
            "device": device,
            "requests": seeds.height,
            "metrics": metrics,
            "timings": timings,
        }
        (output / f"fold_{day}.json").write_text(json.dumps(info, indent=2))
    print(day, groups.height, timings, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("candidates"))
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--days", nargs="+", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-source", action="store_true")
    parser.add_argument("--first-test", type=int, default=-5)
    args = parser.parse_args()
    for target in args.days:
        generate(
            args.cache,
            target,
            args.output,
            limit=args.limit,
            multi_source=args.multi_source,
            device=args.device,
            factors=args.factors,
            seed=args.seed,
            first_test=args.first_test,
        )
