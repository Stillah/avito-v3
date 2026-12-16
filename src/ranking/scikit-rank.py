"""Train DCNv2 on either the four-source union or a preselected top-100 PageRank mix."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl

from src import evaluate as ev
from src.candgen.session import SOURCE_K, SOURCES
from src.ranking import blend
from src.ranking.blend import single
from src.ranking.features import (
    FEATURES,
    PPR_FEATURES,
    QUERY,
    build_features,
    candidate_pool,
)
from src.ranking.ranker import (
    CONFIG,
    fit_ranker,
    ranked_lists,
    score_pool,
    select_pool,
    training_examples,
)


def make_fold(args, day):
    depth = min(day - args.history_start, 7)
    seeds, window, past, groups, contacts = ev.fold_inputs(
        args.cache, day, args.limit, depth
    )
    path = single(args.candidates, f"als_{day}.parquet")
    als = pl.read_parquet(path)
    if groups.height != als.height or groups.join(als, on=ev.GROUP, how="anti").height:
        raise ValueError(f"ALS groups differ from the sampled requests on day {day}")
    ev.validate(als.select(*ev.GROUP, "ids"), window, contacts)
    history = ev.history_lists(ev.eligible_views(past, groups, contacts))
    neighbors = {}
    for name in SOURCES:
        frame = pl.read_parquet(path.with_name(f"{name}_{day}.parquet"))
        if (
            groups.height != frame.height
            or groups.join(frame, on=ev.GROUP, how="anti").height
        ):
            raise ValueError(f"Missing {name} queries")
        neighbors[name] = frame
    pool = candidate_pool(seeds, als, history, neighbors)
    features = build_features(
        pool, seeds, window, past, args.data / "catalog.parquet", day * ev.DAY
    )
    truth = ev.eligible_views(ev.views(args.cache, day), groups, contacts)
    return features, seeds, als, history, truth


def fusion(features):
    """Equal-weight reciprocal rank fusion with constant 60, after anchor removal."""
    weights = [
        60.0 / (60 + pl.col("als_pos")),
        pl.when(pl.col("recent_pos") <= SOURCE_K).then(
            60.0 / (60 + pl.col("recent_pos"))
        ),
    ]
    weights.extend(pl.col(name + "_rank_weight") for name in SOURCES)
    return ranked_lists(
        features.select(
            *QUERY, "item_id", "als_pos", prediction=pl.sum_horizontal(weights)
        )
    )


def prepare_blend_day(args, day, directory):
    """Freeze exactly the selected list for both listwise training and evaluation."""
    selection = json.loads(args.selection.read_text())
    if (
        args.history_start != -28
        or max(selection["days"]) >= args.first_test
        or selection["limit"] != args.limit
        or selection["k"] != blend.K
        or tuple(selection["channels"]) != blend.CHANNELS
        or selection["config"] != blend.policies()[selection["policy"]]
    ):
        raise ValueError(
            "Selection does not match the ranking split or candidate definition"
        )
    meta, frames = blend.read_sources(args.candidates, day)
    seeds, window, past, groups, contacts = ev.fold_inputs(
        args.cache, day, args.limit, meta["history_days"]
    )
    selected = blend.retrieve(seeds, frames, selection["config"])
    ev.validate(selected, window, contacts)
    if selected.filter(
        (pl.col("ids").list.len() > blend.K)
        | pl.col("ids").list.contains(pl.col("anchor_item_id"))
    ).height:
        raise ValueError("Invalid selected list")
    history = ev.history_lists(ev.eligible_views(past, groups, contacts))
    pool = candidate_pool(
        seeds, frames["als"], history, frames, selected=selected, ppr=frames["ppr"]
    )
    if pool.height != selected["ids"].list.len().sum():
        raise ValueError("Feature construction changed the candidate count")
    features = build_features(
        pool, seeds, window, past, args.data / "catalog.parquet", day * ev.DAY
    )
    if not features.select(
        pl.all_horizontal(pl.col(PPR_FEATURES).is_finite()).all()
    ).item():
        raise ValueError("Non-finite model features")
    truth = ev.eligible_views(ev.views(args.cache, day), groups, contacts)
    metrics = ev.score(seeds, selected, truth, history)
    expected = selection["daily"].get(str(day))
    if expected is not None and abs(metrics["recall_at_100"] - expected) > 1e-10:
        raise ValueError("Selection and evaluation disagree on validation recall")
    meta.update(
        selection=selection,
        first_test=args.first_test,
        limit=args.limit,
        pool_rows=features.height,
        missing_als_scores=int(features["als_score_missing"].sum()),
        ppr_matches=int((features["ppr_rank_weight"] > 0).sum()),
        metrics={},
    )
    directory.mkdir(exist_ok=True, parents=True)
    if day < args.first_test:
        examples = training_examples(features, truth, day, columns=PPR_FEATURES)
        examples.write_parquet(directory / f"examples_{day}.parquet")
        meta.update(
            training_rows=examples.height, training_groups=examples["qid"].n_unique()
        )
    else:
        meta["metrics"]["retrieval"] = metrics
        for name, frame in (
            ("features", features),
            ("seeds", seeds),
            ("history", history),
            ("truth", truth),
            ("retrieval", selected),
        ):
            frame.write_parquet(directory / f"{name}_{day}.parquet")
    (directory / f"prepared_{day}.json").write_text(json.dumps(meta, indent=2))
    print(day, features.height, metrics["recall_at_100"], flush=True)


def check_membership(seeds, ranked, retrieved):
    """A permutation of the same <=100 candidates must preserve all recall metrics."""
    rows = (
        seeds.select(QUERY)
        .join(ranked, on=QUERY, how="left", validate="1:1")
        .with_columns(pl.col("ids").fill_null(pl.lit([], dtype=pl.List(pl.Int32))))
    )
    left = rows.sort(QUERY).with_columns(pl.col("ids").list.sort())
    right = (
        retrieved.select(*QUERY, "ids")
        .sort(QUERY)
        .with_columns(pl.col("ids").list.sort())
    )
    if not left.equals(right):
        raise ValueError("DCNv2 changed the selected candidates")
    return rows


def prepare_day(args, day, directory):
    """Write only training rows for training targets. Freeze the test folds separately."""
    if not args.first_train <= day <= args.last_test:
        raise ValueError("Requested day is outside the experiment")
    if getattr(args, "selection", None):
        return prepare_blend_day(args, day, directory)
    meta_path = single(args.candidates, f"fold_{day}.json")
    meta = json.loads(meta_path.read_text())
    if meta["day"] != day or meta["history_days"] != min(7, day - args.history_start):
        raise ValueError("Candidate history does not match the target cutoff")
    features, seeds, als, history, truth = make_fold(args, day)
    directory.mkdir(exist_ok=True, parents=True)
    meta["pool_rows"] = features.height
    meta["first_test"] = args.first_test
    meta["limit"] = args.limit
    if day < args.first_test:
        examples = training_examples(features, truth, day)
        examples.write_parquet(directory / f"examples_{day}.parquet")
        meta.update(
            training_rows=examples.height, training_groups=examples["qid"].n_unique()
        )
    else:
        meta["metrics"]["fusion"] = ev.score(seeds, fusion(features), truth, history)
        # Score all sources on identical labels even when using a custom test split.
        for name in ("als", *SOURCES, "recent"):
            frame = (
                als
                if name == "als"
                else pl.read_parquet(meta_path.with_name(f"{name}_{day}.parquet"))
            )
            frame = frame.select(*ev.GROUP, "ids")
            if name != "als":
                # The 101st source item is only a spare if the anchor is removed.
                frame = (
                    seeds.select(QUERY)
                    .join(frame, on=ev.GROUP)
                    .explode("ids")
                    .filter(pl.col("ids") != pl.col("anchor_item_id"))
                    .group_by(QUERY)
                    .agg(pl.col("ids").head(SOURCE_K))
                )
            metrics = ev.score(seeds, frame, truth, history)
            previous = meta["metrics"].get(name)
            if previous and previous["recall_at_100"] != metrics["recall_at_100"]:
                raise ValueError(f"{name} recall mismatch on day {day}")
            meta["metrics"][name] = metrics
        for name, frame in (
            ("features", features),
            ("seeds", seeds),
            ("history", history),
            ("truth", truth),
        ):
            frame.write_parquet(directory / f"{name}_{day}.parquet")
    (directory / f"prepared_{day}.json").write_text(json.dumps(meta, indent=2))
    print(day, features.height, meta.get("training_rows"), flush=True)


def fit_and_evaluate(args, prepared):
    import torch
    from accelerate.state import AcceleratorState

    started = perf_counter()
    train_days = list(range(args.first_train, args.first_test))
    test_days = list(range(args.first_test, args.last_test + 1))
    metadata, paths = {}, {}
    for day in train_days + test_days:
        f = single(prepared, f"prepared_{day}.json")
        info = json.loads(f.read_text())
        if (
            info["day"] != day
            or info["first_test"] != args.first_test
            or info["limit"] != args.limit
        ):
            raise ValueError("Inconsistent prepared split")
        if info["history_days"] != min(7, day - args.history_start):
            raise ValueError("Unexpected history window")
        metadata[day], paths[day] = info, f.parent
    if len({(m["factors"], m["seed"], m["device"]) for m in metadata.values()}) != 1:
        raise ValueError("Inconsistent iALS configuration")
    selection = info.get("selection")
    if any(m.get("selection") != selection for m in metadata.values()):
        raise ValueError("All folds must use the same retrieval policy")
    columns = PPR_FEATURES if selection else FEATURES
    if getattr(args, "no_ppr_features", False):
        if not selection:
            raise ValueError("The feature ablation needs a selected candidate mix")
        columns = [name for name in columns if not name.startswith("ppr_")]
    config = dict(
        **CONFIG,
        features=columns,
        epochs=args.epochs,
        train_days=train_days,
        history_start=args.history_start,
        factors=info["factors"],
        als_seed=info["seed"],
        als_device=info["device"],
    )
    if selection:
        config["selection"] = selection
    rows = sum(metadata[d]["training_rows"] for d in train_days)
    queries = sum(metadata[d]["training_groups"] for d in train_days)
    if not rows:
        raise ValueError("Training groups contain no positive candidate")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU accelerator to train DCNv2")
    training = pl.scan_parquet([paths[d] / f"examples_{d}.parquet" for d in train_days])
    start = perf_counter()
    model = fit_ranker(
        training.select(*columns, "label", "qid"),
        epochs=args.epochs,
        device=args.device,
        columns=columns,
    )
    actual = AcceleratorState().device.type
    if actual != args.device:
        raise RuntimeError(f"Expected {args.device}, trained on {actual}")
    stats = {
        "ranker": "DCNv2",
        "training_seconds": round(perf_counter() - start, 3),
        "training_rows": rows,
        "training_groups": queries,
        "training_device": actual,
        "parameters": config,
    }
    if actual == "cuda":
        stats["gpu"] = torch.cuda.get_device_name(0)
    print(stats, flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    torch.save(model.model_.state_dict(), args.output / "weights.pt")
    model.save(args.output / "ranker.pkl")
    results = defaultdict(list)
    for day in test_days:
        features, seeds, history, truth = (
            pl.read_parquet(paths[day] / f"{name}_{day}.parquet")
            for name in ("features", "seeds", "history", "truth")
        )
        for name, metrics in metadata[day]["metrics"].items():
            # Earlier prepared folds stored NDCG conditional on a nonempty label set.
            if "ndcg_at_10_nonempty" not in metrics:
                old = metrics["ndcg_at_10"]
                metrics["ndcg_at_10_nonempty"] = old
                metrics["ndcg_at_10"] = (
                    (old or 0) * metrics["scored"] / metrics["requests"]
                    if metrics["requests"]
                    else None
                )
            results[name].append(dict(day=day, **metrics))
        tick = perf_counter()
        scored = score_pool(model, features, columns=columns)
        inference = round(perf_counter() - tick, 4)
        del features
        if selection:
            retrieved = pl.read_parquet(paths[day] / f"retrieval_{day}.parquet")
            retrieved.write_parquet(args.output / f"retrieval_day{day}.parquet")
            pools = [("reranked", scored)]
        else:
            pools = [
                ("hybrid", select_pool(scored, 500, hybrid=True)),
                ("combined", scored),
            ]
        for name, pool in pools:
            ranked = ranked_lists(pool)
            if selection:
                ranked = check_membership(seeds, ranked, retrieved)
            if ranked.height != seeds.height:
                raise ValueError("Missing ranked request")
            metrics = ev.score(seeds, ranked, truth, history)
            reference = metadata[day]["metrics"]["retrieval" if selection else "als"]
            if (
                selection
                and abs(metrics["recall_at_100"] - reference["recall_at_100"]) > 1e-10
            ):
                raise ValueError("Reranking changed recall")
            if metrics["scored"] != reference["scored"]:
                raise ValueError("Inconsistent scored requests")
            results[name].append(dict(day=day, **metrics, inference_seconds=inference))
            ranked.write_parquet(args.output / f"{name}_day{day}.parquet")
            print(
                day, name, metrics["ndcg_at_10"], metrics["recall_at_100"], flush=True
            )
        del pool, scored
    elapsed = perf_counter() - started
    stats.update(
        seconds=round(elapsed, 3),
        folds=list(metadata.values()),
        inference_seconds=sum(
            row["inference_seconds"]
            for row in results["reranked" if selection else "combined"]
        ),
    )
    (args.output / "experiment.json").write_text(json.dumps(stats, indent=2))
    for name, records in results.items():
        ev.write_report(
            args.output / name, records, name, config, 7, args.limit, elapsed
        )


def run(args):
    if not args.first_train < args.first_test <= args.last_test < 0:
        raise ValueError("All training targets must precede the first evaluation day")
    if not -28 <= args.history_start < args.first_train:
        raise ValueError("The first training target needs a preceding history day")
    if args.prepare_days:
        for day in args.prepare_days:
            prepare_day(args, day, args.output)
    elif args.prepared:
        fit_and_evaluate(args, args.prepared)
    else:
        with TemporaryDirectory() as tmp:
            for day in range(args.first_train, args.last_test + 1):
                prepare_day(args, day, Path(tmp))
            fit_and_evaluate(args, Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ev.DATA)
    parser.add_argument("--cache", type=Path, default=Path(".eval_cache"))
    parser.add_argument("--candidates", type=Path, default=Path("candidates"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/session_dcn"))
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--prepare-days", type=int, nargs="+")
    stage.add_argument("--prepared", type=Path)
    parser.add_argument(
        "--no-ppr-features",
        action="store_true",
        help="Control run with the same 100 candidates and no PPR score or rank",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        help="Frozen blend selection.json for feature preparation",
    )
    parser.add_argument("--history-start", type=int, default=-28)
    parser.add_argument("--first-train", type=int, default=-27)
    parser.add_argument("--first-test", type=int, default=-5)
    parser.add_argument("--last-test", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=6)
    run(parser.parse_args())
