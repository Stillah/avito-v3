"""Select a fixed 100-item retrieval policy on pre-test days, without a ranker."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from src import evaluate as ev
from src.candgen.factorization import _top_indices
from src.candgen.session import SOURCES
from src.ranking.features import QUERY

K = 100
CHANNELS = ("als", "ppr", "recent", *SOURCES)


def policies():
    """Weights follow CHANNELS. Reservations take priority and consume one slot per ID."""
    grid = {}

    def add(name, weights, constant=60, reserve=None, count=0):
        grid[name] = {
            "weights": list(weights),
            "constant": constant,
            "reserve": reserve,
            "count": count,
        }

    for i, source in enumerate(CHANNELS):
        add(source, [int(j == i) for j in range(len(CHANNELS))])
    add("four_source_rrf", [1, 0, 1, 1, 1])
    add("five_source_rrf", [1, 1, 1, 1, 1])
    for n in (10, 20, 40, 60, 80):
        for first, other in (
            ("recent", "als"),
            ("recent", "ppr"),
            ("ppr", "als"),
            ("als", "ppr"),
        ):
            add(f"{first}{n}_{other}", grid[other]["weights"], reserve=first, count=n)
    for constant in (10, 60):
        for ppr in (0.25, 0.5, 1, 2):
            for neighbors in (0, 0.125, 0.5):
                for n in (0, 10, 20, 40):
                    name = f"rrf{constant}_ppr{ppr}_neighbors{neighbors}_recent{n}"
                    add(name, [1, ppr, 0, neighbors, neighbors], constant, "recent", n)
    return grid


def single(root, filename):
    paths = list(root.rglob(filename))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {filename}, got {paths}")
    return paths[0]


def read_sources(root, day):
    path = single(root, f"fold_{day}.json")
    info = json.loads(path.read_text())
    if info["day"] != day or info["history_days"] != min(7, day + 28):
        raise ValueError(
            "Candidate history differs from the required pre-cutoff window"
        )
    frames = {
        name: pl.read_parquet(path.with_name(f"{name}_{day}.parquet"))
        for name in CHANNELS
        if name != "ppr"
    }
    frames["ppr"] = pl.read_parquet(single(root, f"raw_day{day}.parquet"))
    return info, frames


def aligned(seeds, frames):
    """Attach each source by its real key. PageRank varies across a buyer's anchors."""
    rows = seeds.select(QUERY)
    for name in CHANNELS:
        keys = QUERY if name == "ppr" else ev.GROUP
        frame = frames[name].select(*keys, pl.col("ids").alias(name))
        rows = rows.join(
            frame, on=keys, how="left", validate="m:1", maintain_order="left"
        )
        if name == "recent":
            # history_lists only emits groups with at least one eligible view.
            if frame.join(seeds.select(keys), on=keys, how="anti").height:
                raise ValueError("Unexpected recent requests")
            rows = rows.with_columns(
                pl.col(name).fill_null(pl.lit([], dtype=frame.schema[name]))
            )
        elif rows[name].null_count() or frame.height != seeds.select(keys).n_unique():
            raise ValueError(f"Mismatched {name} requests")
    return rows.select(*QUERY, *CHANNELS)


def positions(anchor, lists):
    """Return the sorted signed IDs and one-based source ranks. Zero means absent."""
    columns = []
    for source, values in zip(CHANNELS, lists, strict=True):
        ids = np.asarray(values, dtype=np.int32)
        columns.append(ids[ids != anchor][: 500 if source in ("als", "ppr") else K])
    items, indices = np.unique(np.concatenate(columns), return_inverse=True)
    ranks = np.zeros((len(CHANNELS), len(items)), dtype=np.int32)
    offset = 0
    for row, ids in zip(ranks, columns):
        row[indices[offset : offset + len(ids)]] = np.arange(1, len(ids) + 1)
        offset += len(ids)
    return items, ranks


class Blend:
    """Vectorize evaluation of many policies on the same per-request inventory."""

    def __init__(self, configs):
        self.weights = np.array([cfg["weights"] for cfg in configs], dtype=np.float64)
        self.constants = np.array([cfg["constant"] for cfg in configs])
        self.reservations = {}
        for i, cfg in enumerate(configs):
            if cfg["count"]:
                key = (CHANNELS.index(cfg["reserve"]), cfg["count"])
                self.reservations.setdefault(key, []).append(i)

    def scores(self, ranks):
        out = np.empty((len(self.weights), ranks.shape[1]), dtype=np.float64)
        for constant in np.unique(self.constants):
            mask = self.constants == constant
            weights = np.where(ranks > 0, constant / (constant + ranks), 0.0)
            out[mask] = self.weights[mask] @ weights
        for (source, count), policies in self.reservations.items():
            pos = ranks[source]
            keep = np.flatnonzero((pos > 0) & (pos <= count))
            # All reserved items precede all ordinary scores, in source order.
            out[np.ix_(policies, keep)] = (
                self.weights.sum(axis=1).max() + 1.0 / pos[keep]
            )
        return out

    def recalls(self, ranks, hits, n_relevant):
        scores = self.scores(ranks)
        if scores.shape[1] <= K:
            return (scores[:, hits] > 0).sum(axis=1) / n_relevant
        cutoff = np.partition(scores, -K, axis=1)[:, -K, None]
        above = scores > cutoff
        # At the boundary, earlier columns have smaller signed listing IDs.
        tied = (scores == cutoff) & (scores > 0)
        remaining = K - above.sum(axis=1)
        selected = above[:, hits]
        boundary = tied[:, hits].any(axis=1)
        if boundary.any():
            order = np.cumsum(tied[boundary], axis=1, dtype=np.int32)
            selected[boundary] |= tied[boundary][:, hits] & (
                order[:, hits] <= remaining[boundary, None]
            )
        return selected.sum(axis=1) / n_relevant


def retrieve(seeds, frames, policy):
    blend = Blend([policy])
    output = []
    for user, cat, anchor, *lists in aligned(seeds, frames).iter_rows():
        items, ranks = positions(anchor, lists)
        scores = blend.scores(ranks)[0]
        keep = _top_indices(scores, K)
        output.append((user, cat, anchor, items[keep[scores[keep] > 0]].tolist()))
    schema = {**dict.fromkeys(QUERY, pl.Int32), "ids": pl.List(pl.Int32)}
    return pl.DataFrame(output, schema=schema, orient="row")


def compare_day(cache, root, day, grid, limit):
    info, frames = read_sources(root, day)
    seeds, _, _, groups, contacts = ev.fold_inputs(
        cache, day, limit, info["history_days"]
    )
    truth = ev.eligible_views(ev.views(cache, day), groups, contacts)
    labels = truth.group_by(ev.GROUP).agg(labels=pl.col("item_id"))
    rows = aligned(seeds, frames).join(labels, on=ev.GROUP, how="inner")
    blend = Blend(list(grid.values()))
    total = np.zeros(len(grid))
    count = 0
    for _, _, anchor, *lists, targets in rows.iter_rows():
        relevant = set(targets) - {anchor}
        if relevant:
            items, ranks = positions(anchor, lists)
            hits = np.isin(items, list(relevant))
            total += blend.recalls(ranks, hits, len(relevant))
            count += 1
    if not count:
        raise ValueError("No eligible positives on selection day")
    return [
        {"day": day, "policy": name, "scored": count, "recall_at_100": value}
        for name, value in zip(grid, total / count)
    ]


def select(cache, root, output, days, limit=5000):
    if (
        len(set(days)) != len(days)
        or not days
        or not all(-28 < day < -5 for day in days)
    ):
        raise ValueError("Selection days must be distinct and precede day -5")
    grid = policies()
    records = []
    for day in days:
        records.extend(compare_day(cache, root, day, grid, limit))
        print(day, "complete", flush=True)
    daily = pl.DataFrame(records)
    summary = (
        daily.group_by("policy")
        .agg(pl.col("recall_at_100").mean())
        .sort(["recall_at_100", "policy"], descending=[True, False])
    )
    winner = summary.row(0, named=True)
    selection = dict(
        **winner,
        config=grid[winner["policy"]],
        days=days,
        limit=limit,
        channels=CHANNELS,
        k=K,
        policies=len(grid),
    )
    selection["daily"] = {
        str(row["day"]): row["recall_at_100"]
        for row in records
        if row["policy"] == winner["policy"]
    }
    output.mkdir(exist_ok=True, parents=True)
    daily.write_csv(output / "selection_daily.csv")
    summary.write_csv(output / "selection_summary.csv")
    (output / "selection.json").write_text(json.dumps(selection, indent=2))
    print(selection, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("selection"))
    parser.add_argument("--days", type=int, nargs="+", default=list(range(-10, -5)))
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    select(args.cache, args.candidates, args.output, args.days, args.limit)
