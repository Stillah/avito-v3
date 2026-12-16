"""Training and inference data for a learned mixture of next-day retrieval sources."""

import argparse
import json
from pathlib import Path

import polars as pl

from src import evaluate as ev
from src.candgen import intent, session, temporal
from src.ranking import blend
from src.ranking.features import QUERY

c = pl.col
KEY = ["query", "item_id"]
CHANNELS = (*blend.CHANNELS, *temporal.SOURCES, "revisit")
IDS = ["query", *QUERY, "item_id"]
LABELS = ["hit", "n_targets", "sampling_weight"]


def merge(seeds, sources):
    """Unify IDs per anchor and keep separate rank and strength information."""
    signals = {}
    for name in CHANNELS:
        keys = QUERY if name == "ppr" else ev.GROUP
        source = sources[name]
        values = ["ids", "scores"] if "scores" in source.columns else ["ids"]
        size = 500 if name in ("als", "ppr") else 100 if name in ("recent", *session.SOURCES) else 200
        rows = (seeds.select("query", *QUERY).join(source.select(*keys, *values), on=keys)
                .explode(values).filter(c("ids") != c("anchor_item_id"))
                .with_columns(pos=c("ids").cum_count().over("query"))
                .filter(c("pos") <= size).rename({"ids": "item_id"}))
        features = [(60.0 / (60 + c("pos"))).cast(pl.Float32).alias(name + "_rank")]
        if "scores" in values:
            factor = 10000 if name == "ppr" else 1
            score = c("scores") if name == "als" else (c("scores") * factor).log1p()
            features.extend((score.cast(pl.Float32).alias(name + "_score"),
                             (c("scores") / c("scores").max().over("query").clip(lower_bound=1e-10))
                             .clip(-1, 1).cast(pl.Float32).alias(name + "_relative")))
        signals[name] = rows.select(*KEY, *features)
    pool = pl.concat([frame.select(KEY) for frame in signals.values()]).unique(maintain_order=True)
    for source in signals.values():
        pool = pool.join(source, on=KEY, how="left", validate="1:1", maintain_order="left")
    return pool.join(seeds, on="query", how="left", maintain_order="left")


def training_rows(pool, seeds, truth):
    """Keep every positive and all high ranks. Weight sampled tail negatives by inverse probability."""
    positives = truth.select(*ev.GROUP, "item_id").unique()
    labels = (seeds.join(positives, on=ev.GROUP).filter(c("item_id") != c("anchor_item_id"))
              .select(KEY).with_columns(hit=pl.lit(1, dtype=pl.UInt8)))
    counts = labels.group_by("query").len(name="n_targets")
    # Empty queries have zero NDCG and no within-list preference to learn.
    marked = (pool.join(counts, on="query").join(labels, on=KEY, how="left")
              .with_columns(hit=c("hit").fill_null(0)))
    head = pl.any_horizontal([c(name + "_rank").fill_null(0) >= 60 / 100
                              for name in ("als", "ppr", "revisit")])
    retain = head | (c("hit") == 1)
    return (marked.filter(retain | (pl.struct(KEY).hash(seed=42) % 8 == 0))
            .with_columns(sampling_weight=pl.when(retain).then(1).otherwise(8)))


def enrich(pool, buyer, person, items, locations):
    frame = (pool.join(buyer, on=ev.GROUP, how="left")
             .join(person, on=ev.PAIR, how="left")
             .join(items, on="item_id", how="left")
             .join(locations[0], on=["user_id", "location_id"], how="left")
             .join(locations[1], on=["user_id", "region_id"], how="left"))
    delta = c("last") - c("anchor_view_offset_us")
    frame = (frame.with_columns(same_location=c("location_id") == c("anchor_loc"),
                                same_region=c("region_id") == c("anchor_region"),
                                anchor_gap=intent._age(delta.abs()),
                                after_anchor=delta > 0)
             .drop("anchor_loc", "anchor_region", "location_id", "region_id",
                   "anchor_view_offset_us", "last"))
    columns = [key for key in frame.columns if key not in IDS + LABELS]
    labels = LABELS if "hit" in frame.columns else []
    result = frame.select(*IDS, *labels, c(columns).cast(pl.Float32).fill_null(0.0))
    if not result.select(pl.all_horizontal(c(columns).is_finite()).all()).item():
        raise ValueError("Non-finite retrieval features")
    return result, columns


def prepare(data, cache, inputs, output, day, train, batch_size=1000):
    """Labels are attached to training rows only. Test data retains the complete source union."""
    if train and day >= -5:
        raise ValueError("Do not train on any evaluation day")
    meta, sources = blend.read_sources(inputs, day)
    seeds, window, past, groups, contacts = ev.fold_inputs(cache, day, 5000, meta["history_days"])
    seeds = seeds.with_row_index("query")
    for name in temporal.SOURCES:
        sources[name] = pl.read_parquet(blend.single(inputs, f"{name}_{day}.parquet"))
    all_days = pl.concat([ev.events(cache, d) for d in range(-28, day)])
    sources["revisit"], person, buyer = intent.buyer_history(all_days, groups, contacts, day * ev.DAY)
    geo, listings = intent.listing_profiles(window, data / "catalog.parquet", day * ev.DAY)
    locations = intent.location_profiles(person, geo, day * ev.DAY)
    anchors = geo.select(anchor_item_id="item_id", anchor_loc="location_id", anchor_region="region_id")
    seeds = seeds.join(anchors, on="anchor_item_id", how="left", maintain_order="left")
    eligible_ids = pl.concat([listings.select("item_id"), person.select("item_id")]).unique()
    items = eligible_ids.join(geo, on="item_id").join(listings, on="item_id", how="left")
    del geo, listings, eligible_ids, anchors
    truth = ev.eligible_views(ev.views(cache, day), groups, contacts)
    output.mkdir(exist_ok=True, parents=True)
    files = []
    count, kept = 0, 0
    for index, batch in enumerate(seeds.iter_slices(batch_size)):
        pool = merge(batch, sources)
        count += pool.height
        if train:
            pool = training_rows(pool, batch, truth)
        features, columns = enrich(pool, buyer, person, items, locations)
        filename = f"union_{day}_{index}.parquet"
        kept += features.height
        features.write_parquet(output / filename, compression="zstd", compression_level=1)
        files.append(filename)
        del features, pool
    stats = dict(day=day, train=train, rows=kept, union_rows=count, queries=seeds.height,
                 columns=columns, files=files, history_days=meta["history_days"])
    if not train:
        history = ev.history_lists(ev.eligible_views(past, groups, contacts))
        for name, frame in (("seeds", seeds.select(QUERY)), ("history", history),
                            ("truth", truth), ("contacts", contacts)):
            frame.write_parquet(output / f"union_{name}_{day}.parquet")
        stats["sources"] = {name: ev.score(seeds.select(QUERY), frame.select(*ev.GROUP, "ids"),
                                           truth, history)
                            for name, frame in sources.items() if name in (*temporal.SOURCES, "revisit")}
    (output / f"union_{day}.json").write_text(json.dumps(stats, indent=2))
    print(day, "pool", count, "retained", kept, "features", len(columns), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("union"))
    parser.add_argument("--days", type=int, nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    for target in args.days:
        prepare(args.data, args.cache, args.inputs, args.output, target, args.train, args.batch_size)
