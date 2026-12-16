"""Reconstruct the five evaluation days from raw Parquet using independent SQL."""

import argparse
import json
from math import isclose, log2
from pathlib import Path
from statistics import fmean
from time import perf_counter
from tempfile import TemporaryDirectory

import duckdb
import polars as pl

from src import evaluate as ev
from src.ranking.blend import single
from src.ranking.features import QUERY

DAY = 86_400_000_000


def equal_rows(left, right, keys, name):
    lhs = left.select(keys).sort(keys)
    rhs = right.select(keys).sort(keys)
    if not lhs.equals(rhs):
        raise ValueError(f"{name} differs from reference ({lhs.height} vs {rhs.height})")


def reference(db, day):
    start = day * DAY
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE sample AS
        SELECT user_id, catalog_cat, item_id AS anchor_item_id, max(t) AS anchor_view_offset_us
        FROM views_in_catalog WHERE t >= {start - DAY // 4} AND t < {start}
        GROUP BY user_id, catalog_cat, item_id
        ORDER BY hash(user_id, item_id), user_id, item_id LIMIT 5000
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE blocked AS
        SELECT DISTINCT user_id, item_id FROM messages
        WHERE t < {start} AND user_id IN (SELECT user_id FROM sample)
    """)
    seeds = pl.DataFrame(db.execute("SELECT * FROM sample").fetchnumpy())
    contacts = pl.DataFrame(db.execute("SELECT * FROM blocked").fetchnumpy())
    labels = pl.DataFrame(db.execute(f"""
        SELECT DISTINCT q.user_id, q.catalog_cat, q.anchor_item_id, v.item_id
        FROM sample q JOIN views_in_catalog v USING (user_id, catalog_cat)
        WHERE v.t >= {start} AND v.t < {start + DAY} AND v.item_id <> q.anchor_item_id
          AND NOT EXISTS (SELECT 1 FROM blocked m
                          WHERE m.user_id=q.user_id AND m.item_id=v.item_id)
    """).fetchnumpy())
    return seeds, contacts, labels


def direct_metrics(labels, predictions, seen, warm, reranked):
    """Count each request once, even if no label remains after anchor removal."""
    truth = {tuple(key): set(ids) for *key, ids in labels.group_by(QUERY).agg("item_id").iter_rows()}
    previous = {(uid, cat): set(ids) for uid, cat, ids in seen.iter_rows()}
    weights = [1 / log2(2 + pos) for pos in range(10)]
    ideal = [sum(weights[:n]) for n in range(11)]
    totals = dict.fromkeys(("ndcg_at_10", "perfect_order_100", "perfect_seen",
                            "perfect_window", "repeat_gain", "discovery_gain",
                            "with_hit", "with_repeat", "nonempty", "positives"), 0.0)
    for uid, cat, anchor, pool, ranked in predictions.join(
            reranked.rename({"ids": "ranked"}), on=QUERY, validate="1:1").iter_rows():
        if len(pool) != 100 or len(set(pool)) != 100 or set(pool) != set(ranked) or anchor in pool:
            raise ValueError("Invalid top 100 or reranking changed membership")
        targets = truth.get((uid, cat, anchor), set())
        if not targets:
            continue
        repeat = targets.intersection(previous.get((uid, cat), ()))
        divisor = ideal[min(10, len(targets))]
        hits = targets.intersection(pool)
        totals["nonempty"] += 1
        totals["positives"] += len(targets)
        totals["with_hit"] += bool(hits)
        totals["with_repeat"] += bool(repeat)
        totals["perfect_order_100"] += ideal[min(10, len(hits))] / divisor
        totals["perfect_seen"] += ideal[min(10, len(repeat))] / divisor
        totals["perfect_window"] += ideal[min(10, len(targets.intersection(warm)))] / divisor
        for item, w in zip(ranked, weights):
            if item in targets:
                totals["ndcg_at_10"] += w / divisor
                totals["repeat_gain" if item in repeat else "discovery_gain"] += w / divisor
    return {key: int(v) if key in ("nonempty", "positives") else v / predictions.height
            for key, v in totals.items()}


def run(data, cache, inputs, output):
    output.mkdir(parents=True, exist_ok=True)
    results, reports = [], []
    start_time = perf_counter()
    with TemporaryDirectory() as tmp, duckdb.connect(str(Path(tmp) / "reference.db")) as db:
        db.execute("SET threads=2")
        db.execute("SET memory_limit='3GB'")
        db.execute("SET preserve_insertion_order=false")
        # Copy projected raw columns once. Large numbers of small remote
        # reads in DuckDB are slow on Kaggle's mounted data.
        for file, fields in (("catalog", ["item_id", "microcat_id"]),
                             ("history", ["user_id", "item_id", ev.TIME, "event_type"])):
            pl.scan_parquet(data / f"{file}.parquet").select(fields).sink_parquet(
                Path(tmp) / f"{file}.parquet", engine="streaming")
        db.execute("CREATE TABLE catalog AS SELECT item_id, microcat_id AS catalog_cat FROM read_parquet(?)",
                   [str(Path(tmp) / "catalog.parquet")])
        db.execute("""CREATE TABLE messages AS SELECT user_id, item_id, event_time_offset_us AS t
                      FROM read_parquet(?) WHERE event_type='first_text_message'""",
                   [str(Path(tmp) / "history.parquet")])
        db.execute(f"""CREATE TABLE views_in_catalog AS
                      SELECT user_id, item_id, catalog_cat, event_time_offset_us AS t
                      FROM read_parquet(?) JOIN catalog USING (item_id)
                      WHERE event_type='view' AND event_time_offset_us >= {-6*DAY}
                      AND event_time_offset_us < 0""", [str(Path(tmp) / "history.parquet")])
        catalog = pl.scan_parquet(data / "catalog.parquet").select("item_id", catalog_cat="microcat_id")
        for day in range(-5, 0):
            sample, blocked, labels = reference(db, day)
            seeds, window, past, groups, contacts = ev.fold_inputs(cache, day, 5000, 7)
            truth = ev.eligible_views(ev.views(cache, day), groups, contacts)
            seen = ev.history_lists(ev.eligible_views(past, groups, contacts))
            saved_seeds = pl.read_parquet(single(inputs, f"seeds_{day}.parquet"))
            saved_labels = pl.read_parquet(single(inputs, f"truth_{day}.parquet"))
            equal_rows(seeds, sample, [*QUERY, "anchor_view_offset_us"], "sample")
            equal_rows(seeds, saved_seeds, [*QUERY, "anchor_view_offset_us"], "saved sample")
            equal_rows(contacts, blocked, ev.PAIR, "all past contacts")
            equal_rows(truth, saved_labels, [*ev.GROUP, "item_id"], "saved truth")
            expanded = (seeds.join(truth, on=ev.GROUP)
                        .filter(pl.col("anchor_item_id") != pl.col("item_id")))
            equal_rows(expanded, labels, [*QUERY, "item_id"], "per-request truth")
            pool, ranked = (pl.read_parquet(single(inputs, f"{name}_day{day}.parquet")).select(*QUERY, "ids")
                            for name in ("retrieval", "reranked"))
            for frame in (pool, ranked):
                equal_rows(frame, sample, QUERY, "prediction keys")
                ev.validate(frame, catalog, blocked)
            warm = set(window.select("item_id").unique().collect(engine="streaming")["item_id"])
            check = direct_metrics(labels, pool, seen, warm, ranked)
            scores = ev.score(seeds, ranked, truth, seen)
            if not (scores["positives"] == check["positives"] and scores["scored"] == check["nonempty"]
                    and isclose(scores["ndcg_at_10"], check["ndcg_at_10"], abs_tol=1e-12)):
                raise ValueError("Direct NDCG or counts disagree")
            reports.append(dict(day=day, **scores))
            results.append(dict(day=day, requests=sample.height, blocked=blocked.height, **check))
            print(results[-1], flush=True)
    ev.write_report(output / "baseline", reports, "DCNv2 with PPR", {"frozen_through": -6}, 7, 5000, perf_counter() - start_time)
    metrics = {k: fmean(row[k] for row in results) for k in results[0]
               if k not in ("day", "requests", "nonempty", "blocked", "positives")}
    (output / "audit.json").write_text(json.dumps(dict(days=results, means=metrics), indent=2))
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/filters"))
    run(**vars(parser.parse_args()))
