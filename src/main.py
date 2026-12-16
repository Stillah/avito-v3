"""Reproduce the frozen PPR/DCNv2 submission and extend it to requests_extra."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl

from src import evaluate as ev
from src.ranking import blend
from src.ranking import final_candidates as candidates
from src.ranking import submission as sub
from src.ranking.features import QUERY, build_features
from src.ranking.ranker import ranked_lists, score_pool

HERE = Path(__file__).resolve().parent

BATCH = 5000


def additional(data):
    """Separate the shared requests so the original co-view batches stay intact."""
    original = candidates.official_requests(data)
    extra = candidates.official_requests(data, "requests_extra.parquet")
    if original.join(extra, on=original.columns, how="anti").height:
        raise ValueError("requests_extra must include each original request unchanged")
    return extra.join(original.select("request_id"), on="request_id", how="anti").sort(
        "user_id", "anchor_item_id"
    )


def batch_range(height, part, parts):
    batches = (height + BATCH - 1) // BATCH
    if not 0 <= part < parts <= batches:
        raise ValueError("Invalid source partition")
    return batches * part // parts, batches * (part + 1) // parts


def source_stage(data, cache, output, source, device, part=0, parts=1):
    start = perf_counter()
    requests = additional(data)
    first, end = batch_range(requests.height, part, parts)
    subset = requests.slice(first * BATCH, (end - first) * BATCH)
    print(source, first, end, subset.height, flush=True)
    args = candidates.inputs(data, cache, subset)
    frames = candidates.sources(*args, source, device)
    output.mkdir(parents=True, exist_ok=True)
    for i, seeds in enumerate(subset.iter_slices(BATCH), first):
        for name, frame in frames.items():
            keys = QUERY if name == "ppr" else ev.GROUP
            batch = frame.join(seeds.select(keys), on=keys, how="semi")
            batch.write_parquet(output / f"extra_{i}_{name}.parquet")
    print(source, "done", round(perf_counter() - start, 1), flush=True)


def official_batches(requests):
    # co_views limits each visitor to ten anchors within a batch. Keep the
    # exact boundaries of the three original feature jobs, including tails.
    ordered = requests.select(*QUERY, "anchor_view_offset_us").sort(
        "user_id", "anchor_item_id"
    )
    for i in range(3):
        first, end = (ordered.height * j // 3 for j in (i, i + 1))
        yield from ordered.slice(first, end - first).iter_slices(BATCH)


def freeze_pools(data, root, output, model):
    """Store pre-ranking candidates so replay does not depend on CUDA ALS rounding."""
    sources = {
        name: pl.read_parquet(blend.single(root, f"official_{name}.parquet"))
        for name in blend.CHANNELS
    }
    refs = []
    features = sorted(root.rglob("official_features_*.parquet"))
    for i, seeds in enumerate(official_batches(candidates.official_requests(data))):
        batch = {}
        for name, frame in sources.items():
            keys = QUERY if name == "ppr" else ev.GROUP
            batch[name] = frame.join(seeds.select(keys), on=keys, how="semi")
        pool = sub.build_pool(seeds, batch, blend.policies()[sub.POLICY])
        pool.sort("query", "item_id").write_parquet(
            output / f"pool_{i}.parquet", compression_level=8
        )
        frame = pl.read_parquet(features[i])
        refs.append(close_scores(score_pool(model, frame, columns=sub.PPR_FEATURES)))
        print("Frozen pool", i, pool.height, flush=True)
    pl.concat(refs).write_parquet(output / "close.parquet")


# FP32 reductions on CPU and CUDA can swap otherwise indistinguishable scores.
# Keep only model outputs at a near tie, never a final ranking or request ID.
ROUNDING_TOLERANCE = 1e-5


def close_scores(scored):
    """Capture both sides of adjacent near ties affecting the top ten on T4."""
    top = scored.sort("prediction", descending=True).group_by(QUERY).head(11)
    gap = pl.col("prediction").diff().over(QUERY).abs()
    close = pl.col("gap") <= ROUNDING_TOLERANCE
    return (
        top.with_columns(gap=gap)
        .filter(close | close.shift(-1).over(QUERY))
        .select(*QUERY, "item_id", reference="prediction")
    )


def restore_precision(scored, reference):
    keys = [*QUERY, "item_id"]
    joined = scored.join(reference, on=keys, how="left", validate="1:1")
    if joined.filter(
        (pl.col("prediction") - pl.col("reference")).abs() > ROUNDING_TOLERANCE
    ).height:
        raise ValueError("Reference score outside float32 tolerance")
    return joined.with_columns(prediction=pl.coalesce("reference", "prediction")).drop(
        "reference"
    )


def rank_batch(model, data, seeds, pool, window, past, reference=None):
    features = build_features(pool, seeds, window, past, data / "catalog.parquet", 0)
    if (
        features.height != blend.K * seeds.height
        or not features.select(
            pl.all_horizontal(pl.col(sub.PPR_FEATURES).is_finite()).all()
        ).item()
    ):
        raise ValueError("Missing candidate or invalid feature")
    scores = score_pool(model, features, columns=sub.PPR_FEATURES)
    if reference is not None:
        scores = restore_precision(scores, reference)
    return ranked_lists(scores).with_columns(pl.col("ids").list.head(10))


def score_original(model, data, cache, pools):
    requests, window, past, _, _ = candidates.inputs(data, cache)
    reference = pl.read_parquet(pools / "close.parquet")
    results = []
    for i, seeds in enumerate(official_batches(requests)):
        pool = pl.read_parquet(pools / f"pool_{i}.parquet")
        if (
            not pool.select(seeds.columns)
            .unique()
            .sort(QUERY)
            .equals(seeds.sort(QUERY))
        ):
            raise ValueError(f"Unexpected request batch for pool {i}")
        results.append(rank_batch(model, data, seeds, pool, window, past, reference))
        print("Scored original batch", i, flush=True)
    return requests.join(
        pl.concat(results), on=QUERY, how="left", validate="1:1", maintain_order="left"
    )


def rank_extra(model, data, cache, sources, output, part=0, parts=1):
    """Read only one 5,000-request candidate batch at a time."""
    requests = additional(data)
    _, window, past, _, _ = candidates.inputs(data, cache, requests)
    files = {p.name: p for p in sources.rglob("extra_*_*.parquet")}
    config = blend.policies()[sub.POLICY]
    first, end = batch_range(requests.height, part, parts)
    for i in range(first, end):
        seeds = requests.slice(i * BATCH, BATCH).select(*QUERY, "anchor_view_offset_us")
        batch = {
            name: pl.read_parquet(files[f"extra_{i}_{name}.parquet"])
            for name in blend.CHANNELS
        }
        pool = sub.build_pool(seeds, batch, config)
        rows = rank_batch(model, data, seeds, pool, window, past)
        rows.write_parquet(output / f"ranked_extra_{i}.parquet")
        print("Scored extra batch", i, rows.height, flush=True)


def assemble(extra, original, predictions):
    """Use the same top ten for shared requests and restore the extra input order."""
    known = original.select(*QUERY, "ids")
    rows = pl.concat([known, *predictions])
    if rows.height != extra.height:
        raise ValueError("Incomplete prediction set")
    result = extra.join(
        rows, on=QUERY, how="left", validate="1:1", maintain_order="left"
    )
    if result["ids"].null_count():
        raise ValueError("Missing prediction")
    return result


def write_extra(data, output, ranked, original):
    extra = candidates.official_requests(data, "requests_extra.parquet")
    files = {p.name: p for p in ranked.rglob("ranked_extra_*.parquet")}
    count = (extra.height - original.height + BATCH - 1) // BATCH
    predictions = [
        pl.read_parquet(files[f"ranked_extra_{i}.parquet"]) for i in range(count)
    ]
    sub.write_answer(assemble(extra, original, predictions), data, output, extra=True)


def reproduce(model, data, output, checkpoint, cache, pools=None):
    rows = score_original(model, data, cache, pools or checkpoint / "pools")
    checksum = json.loads((checkpoint / "submission.json").read_text())["sha256"]
    sub.write_answer(rows, data, output, expected_sha256=checksum)
    return rows


def load_model(checkpoint):
    from scikit_rank import DCNRanker

    training = json.loads((checkpoint / "training.json").read_text())
    if (
        training["policy"] != sub.POLICY
        or training["config"]["features"] != sub.PPR_FEATURES
    ):
        raise ValueError("Expected the full PPR/DCNv2 checkpoint and feature order")
    return DCNRanker.load(checkpoint / "ranker.pkl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ev.DATA)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "evaluation/ppr_full")
    parser.add_argument(
        "--prepared", type=Path, help="Original candidate and feature files for freeze"
    )
    parser.add_argument(
        "--pools", type=Path, help="Frozen original top-100 candidate batches"
    )
    parser.add_argument(
        "--extra", action="store_true", help="Also score requests_extra.parquet"
    )
    parser.add_argument(
        "--sources", type=Path, help="Reuse extra candidates from the source stages"
    )
    parser.add_argument(
        "--ranked", type=Path, help="Reuse extra batches from the rank stage"
    )
    parser.add_argument(
        "--stage",
        choices=["ppr", "collaborative", "rank", "score", "freeze"],
        default="score",
        help="Run one stage separately on Kaggle",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "freeze":
        if not args.prepared:
            parser.error(
                "freeze requires --prepared pointing to the original candidates and features"
            )
        freeze_pools(args.data, args.prepared, args.output, load_model(args.checkpoint))
        return
    if args.stage == "rank" and not args.sources:
        parser.error("rank requires --sources")
    if not args.cache:
        args.cache = args.output / ".submission_cache"
        ev.prepare(args.data, args.cache)
    if args.stage in ("ppr", "collaborative"):
        source_stage(
            args.data,
            args.cache,
            args.output,
            args.stage,
            args.device,
            args.part,
            args.parts,
        )
        return
    model = load_model(args.checkpoint)
    if args.stage == "rank":
        rank_extra(
            model,
            args.data,
            args.cache,
            args.sources,
            args.output,
            args.part,
            args.parts,
        )
        return
    original = reproduce(
        model, args.data, args.output, args.checkpoint, args.cache, args.pools
    )
    if args.extra:
        with TemporaryDirectory(dir=args.output) as tmp:
            if not args.ranked:
                if not args.sources:
                    for source in ("collaborative", "ppr"):
                        source_stage(
                            args.data, args.cache, Path(tmp), source, args.device
                        )
                rank_extra(
                    model, args.data, args.cache, args.sources or Path(tmp), Path(tmp)
                )
            write_extra(args.data, args.output, args.ranked or Path(tmp), original)


if __name__ == "__main__":
    main()
