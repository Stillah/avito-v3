"""Walk-forward evaluation of next-day Avito recommendations."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import polars as pl

from src.metrics import MAX_K, METRICS, means, retrieval_metrics, rolling
from src.utils.plot_evaluation import plot

DATA = Path(__file__).resolve().parents[1] / "bootcamp_w1_2027" / "public_dataset"
DAY = 86_400_000_000
TIME = "event_time_offset_us"
PAIR = ["user_id", "item_id"]
GROUP = ["user_id", "catalog_cat"]
c = pl.col


def prepare(data, cache):
    """Reuse existing day partitions or create them from the two public files."""
    catalog, history = (data / f"{name}.parquet" for name in ("catalog", "history"))
    source = [
        [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns]
        for p in (catalog, history)
    ]
    manifest = cache / "manifest.json"
    if manifest.exists():
        info = json.loads(manifest.read_text(encoding="utf8"))
        if info["source"] != source:
            raise ValueError("Data changed. Choose an empty --cache directory.")
        return info["first_day"]
    if cache.exists() and any(cache.iterdir()):
        raise ValueError(f"Missing manifest in nonempty cache {cache}")

    events = pl.scan_parquet(history).select(*PAIR, "event_type", TIME)
    first, last = (
        events.select(c(TIME).min(), end=c(TIME).max())
        .collect(engine="streaming")
        .row(0)
    )
    if first is None or first >= -DAY or last >= 0:
        raise ValueError("Expected at least two days of negative offsets")
    print("Preparing day partitions...", flush=True)
    items = pl.scan_parquet(catalog).select("item_id", catalog_cat="microcat_id")
    days = pl.PartitionBy(
        cache / "days", key={"day": c(TIME) // DAY}, include_key=False
    )
    events.join(items, on="item_id", how="left").sink_parquet(
        days, mkdir=True, engine="streaming", row_group_size=64_000
    )
    (
        events.filter(c("event_type") == "first_text_message")
        .group_by(PAIR)
        .agg(first_message=c(TIME).min())
        .sink_parquet(cache / "contacts.parquet", engine="streaming")
    )
    info = {"source": source, "first_day": first // DAY}
    manifest.write_text(json.dumps(info), encoding="utf8")
    return info["first_day"]


def events(cache, day):
    return pl.scan_parquet(
        cache / "days" / f"day={day}" / "*.parquet", hive_partitioning=False
    ).filter(
        c("catalog_cat").is_not_null(),
        c(TIME).is_between(day * DAY, (day + 1) * DAY, closed="left"),
    )


def views(cache, day):
    return (
        events(cache, day)
        .filter(c("event_type") == "view")
        .select(*GROUP, "item_id", TIME)
    )


def requests(past, cutoff, limit):
    seeds = (
        past.filter(c(TIME).is_between(cutoff - DAY // 4, cutoff, closed="left"))
        .group_by(*GROUP, "item_id")
        .agg(anchor_view_offset_us=c(TIME).max())
        .rename({"item_id": "anchor_item_id"})
        .collect(engine="streaming")
    )
    if limit and limit < seeds.height:
        # Match the original benchmark's two-column signed Int32 hash exactly.
        import duckdb

        pairs = {
            "user_id": seeds["user_id"].to_numpy(),
            "anchor": seeds["anchor_item_id"].to_numpy(),
            "idx": np.arange(seeds.height),
        }
        with duckdb.connect(config={"threads": 1}) as db:
            db.register("pairs", pairs)
            idx = db.execute(
                """
                SELECT idx FROM pairs ORDER BY hash(user_id, anchor), user_id, anchor LIMIT ?
            """,
                [limit],
            ).fetchnumpy()["idx"]
        seeds = seeds[idx]
    return seeds.sort("user_id", "anchor_item_id")


def eligible_views(frame, groups, contacts):
    return (
        frame.join(groups.lazy(), on=GROUP, how="semi")
        .join(contacts.lazy(), on=PAIR, how="anti")
        .group_by(*GROUP, "item_id")
        .agg(last_view=c(TIME).max())
        .collect(engine="streaming")
    )


def recent(past, groups, contacts):
    return history_lists(eligible_views(past, groups, contacts)).with_columns(
        ids=c("ids").list.head(MAX_K + 1)
    )


def history_lists(seen):
    return (
        seen.sort(["last_view", "item_id"], descending=[True, False])
        .group_by(GROUP)
        .agg(ids=c("item_id"))
    )


def validate(ranked, past, contacts):
    """Accept shared rankings or a separate list for each anchor."""
    keys = GROUP + (["anchor_item_id"] if "anchor_item_id" in ranked.columns else [])
    if ranked.select(keys).is_duplicated().any() or ranked["ids"].null_count():
        raise ValueError("Repeated key or null predictions")
    if ranked.filter(c("ids").list.contains(None)).height:
        raise ValueError("Null item ID")
    if ranked.filter(
        (c("ids").list.n_unique() != c("ids").list.len())
        | (c("ids").list.len() > MAX_K + 1)
    ).height:
        raise ValueError("Repeated or excessive predictions")
    items = (
        ranked.lazy()
        .filter(c("ids").list.len() > 0)
        .explode("ids")
        .rename({"ids": "item_id"})
    )
    if (
        items.join(contacts.lazy(), on=PAIR, how="semi")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    ):
        raise ValueError("Previously messaged prediction")
    available = past.select("catalog_cat", "item_id").unique()
    invalid = items.join(available, on=["catalog_cat", "item_id"], how="anti")
    if invalid.select(pl.len()).collect(engine="streaming").item():
        raise ValueError("Prediction outside the category's inventory")


def score(seeds, ranked, truth, history=None):
    """Average NDCG over all requests. Scored counts requests with recall labels."""
    targets = truth.group_by(GROUP).agg(targets=c("item_id"))
    keys = GROUP + (["anchor_item_id"] if "anchor_item_id" in ranked.columns else [])
    totals = dict.fromkeys(METRICS, 0.0)
    counts = dict.fromkeys(METRICS, 0)
    positives = 0
    for batch in seeds.iter_slices(10_000):
        rows = batch.join(ranked, on=keys, how="left").join(
            targets, on=GROUP, how="left"
        )
        if history is None:
            rows = rows.with_columns(history=pl.lit(None))
        else:
            rows = rows.join(history.rename({"ids": "history"}), on=GROUP, how="left")
        for anchor, ids, labels, seen in rows.select(
            "anchor_item_id", "ids", "targets", "history"
        ).iter_rows():
            relevant = set(labels or []) - {anchor}
            predictions = [x for x in (ids or []) if x != anchor][:MAX_K]
            previous = (
                None if history is None else [x for x in (seen or []) if x != anchor]
            )
            positives += len(relevant)
            for name, value in retrieval_metrics(
                predictions, relevant, previous
            ).items():
                if value is not None:
                    totals[name] += value
                    counts[name] += 1
    if counts["ndcg_at_10"] != seeds.height:
        raise ValueError("Expected exactly one ranking per sampled request")
    scored = counts["ndcg_at_10_nonempty"]
    return dict(
        requests=seeds.height,
        scored=scored,
        no_positives=seeds.height - scored,
        positives=positives,
        seen_scored=counts["seen_recall_at_100"],
        unseen_scored=counts["unseen_recall_at_100"],
        **{k: totals[k] / counts[k] if counts[k] else None for k in METRICS},
    )


def prediction_frame(source, seeds, day):
    """Read submission-style IDs, explicit user/anchor pairs or grouped rankings."""
    frame = (
        source
        if isinstance(source, pl.DataFrame)
        else pl.read_csv(source, infer_schema=False)
    )
    if "day" in frame.columns:
        frame = frame.filter(c("day").cast(pl.Int32) == day)
    field = "ids" if "ids" in frame.columns else "item_ids"
    if field not in frame.columns:
        raise ValueError("Expected ids or item_ids")
    dtype = frame.schema[field]
    ids = c(field)
    if dtype == pl.String:
        ids = ids.fill_null("").str.extract_all(r"\S+")
    elif not isinstance(dtype, pl.List) or not (
        dtype.inner.is_integer() or dtype.inner == pl.Null
    ):
        raise ValueError("Expected a list of integer IDs or space-separated IDs")
    pair = ["user_id", "anchor_item_id"]
    if set(pair) <= set(frame.columns):
        keys = pair
    elif "request_id" in frame.columns:
        seeds = seeds.with_columns(
            request_id=pl.concat_str(pl.lit("r"), *pair, separator="_")
        )
        keys = ["request_id"]
    elif set(GROUP) <= set(frame.columns):
        keys = GROUP
        seeds = seeds.select(GROUP).unique()
    else:
        raise ValueError(
            "Supply request_id, user_id/anchor_item_id or user_id/catalog_cat"
        )
    for key in keys:
        if seeds.schema[key].is_integer() and not (
            frame.schema[key].is_integer() or frame.schema[key] == pl.String
        ):
            raise ValueError(f"Invalid key type for {key}")
    frame = frame.select(
        *[c(k).cast(seeds.schema[k]) for k in keys], ids=ids.cast(pl.List(pl.Int32))
    )
    joined = frame.join(seeds, on=keys, how="inner")
    if joined.height != frame.height:
        raise ValueError("Unknown request or group for this day and sample")
    return joined.select(*GROUP, *([] if keys == GROUP else ["anchor_item_id"]), "ids")


def fold_inputs(cache, day, limit, history_days):
    """Sample once and read only pre-cutoff inputs for this target day."""
    cache = Path(cache)
    if day >= 0 or limit < 0:
        raise ValueError("Expected a negative target day and nonnegative request limit")
    if history_days < 1:
        raise ValueError("history_days must be positive")
    cutoff = day * DAY
    seeds = requests(views(cache, day - 1), cutoff, limit)
    window = pl.concat([events(cache, d) for d in range(day - history_days, day)])
    past = window.filter(c("event_type") == "view").select(*GROUP, "item_id", TIME)
    groups = seeds.select(GROUP).unique()
    contacts = (
        pl.scan_parquet(cache / "contacts.parquet")
        .filter(c("first_message") < cutoff)
        .select(PAIR)
        .join(groups.lazy().select("user_id"), on="user_id", how="semi")
        .collect(engine="streaming")
    )
    return seeds, window, past, groups, contacts


def run_day(
    cache,
    day,
    limit,
    predictor,
    *,
    history_days=1,
    model=None,
    params=None,
    candidate_dir=None,
):
    """Accept an existing callback, a Polars DataFrame, or a CSV path."""
    cache = Path(cache)
    seeds, window, past, groups, contacts = fold_inputs(cache, day, limit, history_days)
    cutoff = day * DAY
    timings = {}
    inventory = past
    if model == "als":
        from src.candgen.als import recommend

        options = dict(params or {})
        if candidate_dir is not None:
            options["return_scores"] = True
        ranked = recommend(
            window, groups, contacts, cutoff=cutoff, timings=timings, **options
        )
        inventory = window
    elif callable(predictor):
        start = perf_counter()
        ranked = predictor(past, groups, contacts)
        if predictor is recent:
            timings.update(
                training_seconds=0.0, inference_seconds=perf_counter() - start
            )
    else:
        ranked = prediction_frame(predictor, seeds, day)
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf8"))
        inventory = pl.scan_parquet(manifest["source"][0][0]).select(
            "item_id", catalog_cat="microcat_id"
        )
    validate(ranked, inventory, contacts)
    if model == "als" and candidate_dir is not None:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        ranked.write_parquet(candidate_dir / f"als_{day}.parquet")
    history = history_lists(eligible_views(past, groups, contacts))
    truth = eligible_views(views(cache, day), groups, contacts)
    return dict(
        day=day,
        **score(seeds, ranked, truth, history),
        **{k: round(v, 4) for k, v in timings.items()},
    )


def benchmark(predictions, *, cache, day, limit=5000, history_days=7):
    """Score one historical day from a Polars DataFrame or CSV path."""
    if not isinstance(predictions, (pl.DataFrame, str, Path)):
        raise TypeError("Pass a Polars DataFrame or a CSV path")
    return run_day(cache, day, limit, predictions, history_days=history_days)


def write_report(output, rows, model, params, history_days, limit, seconds):
    """Write daily metrics, trailing means and a summary for any model."""
    rolling(rows)
    totals = (
        "requests",
        "scored",
        "no_positives",
        "seen_scored",
        "unseen_scored",
        "training_seconds",
        "inference_seconds",
    )
    summary = dict(
        model=model,
        parameters=params,
        history_days=history_days,
        limit=limit,
        window=7,
        scored_days=sum(r["requests"] > 0 for r in rows),
        daily_mean=means(rows),
        ndcg_empty_targets="zero",
        seconds=round(seconds, 3),
        **{k: sum(r[k] for r in rows) for k in totals if k in rows[0]},
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "daily.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(report + "\n", encoding="utf8")
    plot(output)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=Path(".eval_cache"))
    parser.add_argument("--output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", choices=["recent", "als"], default="als")
    source.add_argument(
        "--predictions", type=Path, help="CSV with day, request_id and item_ids"
    )
    parser.add_argument("--start-day", type=int, default=-5)
    parser.add_argument("--end-day", type=int, default=-1)
    parser.add_argument("--history-days", type=int)
    parser.add_argument(
        "--limit", type=int, default=5000, help="Requests per day, 0 for all"
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Training device for implicit-feedback ALS",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        help="Save ALS candidates with scores for reranking",
    )
    parser.add_argument("--alpha", type=float, default=10)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--half-life-days", type=float, default=2)
    args = parser.parse_args()
    if args.predictions:
        args.model = "external"
    if args.device == "cuda" and args.model != "als":
        parser.error("--device cuda is supported only for --model als")
    if args.candidate_dir is not None and args.model != "als":
        parser.error("--candidate-dir requires --model als")
    if args.history_days is None:
        args.history_days = 1 if args.model == "recent" else 7
    if args.history_days < 1:
        parser.error("--history-days must be positive")
    if args.limit < 0 or min(args.epochs, args.factors) <= 0 or args.seed < 0:
        parser.error("Use positive epochs and factors, nonnegative limit and seed")
    started = perf_counter()
    first = prepare(args.data, args.cache)
    earliest = first + args.history_days
    if not earliest <= args.start_day <= args.end_day < 0:
        parser.error(
            f"With {args.history_days} days of history choose target days from {earliest} to -1"
        )
    predictor = recent if args.model == "recent" else None
    if args.predictions:
        predictor = pl.read_csv(args.predictions, infer_schema=False)
        if args.start_day != args.end_day and "day" not in predictor.columns:
            parser.error("Multiple days require a day column")
    params = {}
    if args.model == "als":
        params = {
            "epochs": args.epochs,
            "factors": args.factors,
            "seed": args.seed,
            "alpha": args.alpha,
            "regularization": args.regularization,
            "half_life_days": args.half_life_days,
            "device": args.device,
        }
    rows = []
    for day in range(args.start_day, args.end_day + 1):
        start = perf_counter()
        row = run_day(
            args.cache,
            day,
            args.limit,
            predictor,
            history_days=args.history_days,
            model=args.model,
            params=params,
            candidate_dir=args.candidate_dir,
        )
        row["seconds"] = round(perf_counter() - start, 3)
        rows.append(row)
        print(row, flush=True)
    suffix = f"_{args.history_days}d" if args.history_days != 1 else ""
    if args.device == "cuda":
        suffix += f"_cuda_{args.factors}"
    output = args.output or Path("evaluation") / (args.model + suffix)
    write_report(
        output,
        rows,
        args.model,
        params,
        args.history_days,
        args.limit,
        perf_counter() - started,
    )


if __name__ == "__main__":
    main()
