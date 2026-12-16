"""Balance the aggregate contribution of views, favorites and first messages."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import polars as pl

KINDS = ("view", "favorite", "first_text_message")
TIME = "event_time_offset_us"
DAY = 86_400_000_000


def frequencies(events, cutoff):
    rows = (events.filter(pl.col(TIME) < cutoff, pl.col("event_type").is_in(KINDS))
            .group_by("event_type").len().collect(engine="streaming"))
    return dict(rows.iter_rows())


def inverse_frequency(counts):
    """Set a view to one. Absent types get neutral, finite weights."""
    views = max(1, counts.get("view", 0))
    return {kind: views / counts[kind] if counts.get(kind) else 1.0 for kind in KINDS}


@lru_cache(maxsize=128)
def _counts(folder, day):
    # Immutable daily partitions keep all actions, including off-catalog items.
    raw = pl.scan_parquet(folder / "*.parquet", hive_partitioning=False)
    return frequencies(raw, (day + 1) * DAY)


def profile(cache, day):
    """Fit global rates using the complete history strictly before the target day."""
    if day > 0:
        raise ValueError("Expected a historical target or official day zero")
    totals = Counter()
    for folder in sorted((Path(cache) / "days").glob("day=*")):
        index = int(folder.name.split("=")[1])
        if index < day:
            totals.update(_counts(folder, index))
    if not totals:
        raise ValueError("No prior events available for weighting")
    return {"counts": dict(totals), "weights": inverse_frequency(totals)}


def strength(events, cutoff, weights=None):
    """For standalone calls estimate from the provided pre-cutoff stream."""
    if weights is None:
        weights = inverse_frequency(frequencies(events, cutoff))
    return pl.col("event_type").replace_strict(weights, return_dtype=pl.Float64)
