"""Snapshot feature lookup and time-ordered, per-buyer/category sequence sampling."""

from dataclasses import dataclass, fields
from pathlib import Path
import json

import numpy as np
import polars as pl
import torch

from src.evaluate import DAY, GROUP, PAIR, TIME

SECONDS = DAY // 1_000_000
EVENTS = {"view": 0, "favorite": 1, "first_text_message": 2}
GEO = ["location_id", "region_id", "catalog_cat"]


def load_catalog(path):
    # Reuse the same geographic indices in every fold, including cold listings.
    frame = pl.read_parquet(path, columns=["item_id", "location_id", "region_id", "microcat_id"])
    frame = frame.rename({"microcat_id": "catalog_cat"})
    return frame.with_columns(
        pl.col(name).rank("dense").fill_null(0).cast(pl.Int32).alias(f"code_{name}")
        for name in GEO
    ).select("item_id", "catalog_cat", *[f"code_{name}" for name in GEO])


class FrozenVectors:
    def __init__(self, folder, train_start, *, shared_end=None):
        folder = Path(folder)
        self.info = json.loads((folder / "item2vec.json").read_text())
        if shared_end is not None:
            if (self.info.get("start_day") != train_start or
                    self.info["end_day_exclusive"] != shared_end):
                raise ValueError("Shared Item2Vec dates must match the entire pre-evaluation training period")
        elif self.info["end_day_exclusive"] > train_start:
            raise ValueError("Item2Vec pretraining overlaps Transformer training")
        self.ids = np.load(folder / "items.npy", mmap_mode="r")
        self.vectors = np.load(folder / "vectors.npy", mmap_mode="r")

    def lookup(self, ids):
        """A reproducible signed random code distinguishes out-of-vocabulary listings."""
        ix = np.searchsorted(self.ids, ids).clip(max=len(self.ids) - 1)
        known = self.ids[ix] == ids
        vectors = self.vectors[ix]
        if not known.all():
            # Mix the signed ID with independent salts, without relying on fold order.
            salt = np.random.default_rng(42).integers(0, 2**32, self.info["dim"], dtype=np.uint32)
            h = ids[~known, None].astype(np.uint32) ^ salt
            h = (h ^ (h >> 16)) * np.uint32(0x7FEB352D)
            h = (h ^ (h >> 15)) * np.uint32(0x846CA68B)
            vectors[~known] = ((h >> 31).astype(np.float32) * 2 - 1) / np.sqrt(len(salt))
        return vectors, known


class Inventory:
    """Compact, category-contiguous item table built solely from this fold's events."""
    def __init__(self, window, catalog, vectors, device):
        active = window.group_by("item_id").len().collect(engine="streaming")
        frame = active.join(catalog, on="item_id").sort("catalog_cat", "item_id")
        self.ids = frame["item_id"].to_numpy()
        cats, starts = np.unique(frame["catalog_cat"].to_numpy(), return_index=True)
        self.ranges = {int(cat): (int(start), int(stop)) for cat, start, stop in
                       zip(cats, starts, [*starts[1:], len(self.ids)])}
        self.index = frame.select("item_id").with_row_index("idx")
        codes = frame.select([f"code_{name}" for name in GEO]).to_numpy()
        self.codes = torch.as_tensor(codes.copy(), device=device)
        self.vectors = torch.empty(len(frame), vectors.info["dim"], dtype=torch.float16, device=device)
        self.known = torch.empty(len(frame), dtype=torch.bool, device=device)
        for i in range(0, len(frame), 100_000):
            x, known = vectors.lookup(self.ids[i:i + 100_000])
            self.vectors[i:i + len(x)] = torch.from_numpy(x)
            self.known[i:i + len(x)] = torch.from_numpy(known)


def sequences(window, inventory, groups=None, contacts=None):
    """Sort interactions deterministically and optionally mark contact exclusions."""
    frame = window
    if groups is not None:
        frame = frame.join(groups.lazy(), on=GROUP, how="semi")
    frame = frame.join(inventory.index.lazy(), on="item_id")
    if contacts is not None:
        frame = frame.join(contacts, on=PAIR, how="left")
    return (frame.with_columns(
                kind=pl.col("event_type").replace_strict(EVENTS, return_dtype=pl.Int32),
                ts=(pl.col(TIME) // 1_000_000).cast(pl.Int32))
            .sort(*GROUP, "ts", "item_id", "kind")
            .select(*GROUP, "ts", pl.col("idx").cast(pl.Int32), "kind",
                    *([(pl.col("first_message") // 1_000_000).fill_null(0)
                       .cast(pl.Int32).alias("contact")] if contacts is not None else []))
            .collect(engine="streaming"))


def boundaries(frame):
    buyer = frame["user_id"].to_numpy()
    cat = frame["catalog_cat"].to_numpy()
    change = (buyer[1:] != buyer[:-1]) | (cat[1:] != cat[:-1])
    return np.r_[0, np.flatnonzero(change) + 1, len(frame)]


@dataclass
class Samples:
    starts: np.ndarray
    lengths: np.ndarray
    positions: np.ndarray
    targets: np.ndarray
    categories: np.ndarray


def sample_actions(frame, cutoff, max_len, positions, rng, *, daily_windows=False):
    """Sample up to P prefixes per window and one later 24h view per prefix.

    Limit temporary arrays on long runs by splitting only between buyer/category
    sequences. Event offsets in the result always address the original frame.
    """
    bounds = boundaries(frame)
    if daily_windows:
        edges = np.searchsorted(bounds, np.arange(0, len(frame), 1_000_000))
        edges = np.unique(np.r_[edges, len(bounds) - 1])
    else:
        edges = [0, len(bounds) - 1]
    parts = []
    for left, right in zip(edges, edges[1:]):
        offset = bounds[left]
        block = frame.slice(int(offset), int(bounds[right] - offset))
        part = _sample_block(block, bounds[left:right+1] - offset, cutoff, max_len,
                             positions, rng, daily_windows)
        if part is not None:
            part.starts += offset
            parts.append(part)
    if not parts:
        raise ValueError("No eligible future views in the training period")
    if len(parts) == 1:
        return parts[0]
    return Samples(**{field.name: np.concatenate([getattr(part, field.name) for part in parts])
                      for field in fields(Samples)})


def _sample_block(frame, bounds, cutoff, max_len, positions, rng, daily_windows):
    # Packed timestamp keys allow independent binary searches without self-joins.
    group = np.repeat(np.arange(len(bounds) - 1, dtype=np.int32), np.diff(bounds))
    ts = frame["ts"].to_numpy()
    item = frame["idx"].to_numpy()
    contact = frame["contact"].to_numpy()
    views = np.flatnonzero(frame["kind"].to_numpy() == EVENTS["view"])
    key = (group.astype(np.int64) << 32) + ts
    at = np.flatnonzero(ts + SECONDS < cutoff)
    view_key = key[views]
    lo = np.searchsorted(view_key, key[at], side="right")
    hi = np.searchsorted(view_key, key[at] + SECONDS, side="right")
    valid = hi > lo
    at, lo, hi = at[valid], lo[valid], hi[valid]
    # Reject same-item and already-contacted draws. Never replace them with
    # negatives. Unresolved prefixes are skipped after eight attempts.
    target = np.full(len(at), -1, dtype=np.int32)
    pending = np.arange(len(at))
    for _ in range(8):
        if len(pending) == 0:
            break
        src = at[pending]
        dst = views[rng.integers(lo[pending], hi[pending])]
        ok = (item[src] != item[dst]) & (ts[src] < contact[dst])
        target[pending[ok]] = item[dst[ok]]
        pending = pending[~ok]
    valid = target >= 0
    at, target = at[valid], target[valid]
    if not len(at):
        return None
    if daily_windows:
        # Assign each prefix to one day and one max_len chunk within that day.
        # Targets may cross midnight. Context can overlap earlier chunks.
        day = ts[at] // SECONDS
        change = (np.diff(group[at]) != 0) | (np.diff(day) != 0)
        first = np.maximum.accumulate(np.where(np.r_[True, change], at, 0))
        chunk = (at - first) // max_len
        change |= np.diff(chunk) != 0
        stops = np.flatnonzero(np.r_[change, True])
        counts = np.diff(np.r_[-1, stops])
        inverse = np.repeat(np.arange(len(stops)), counts)
        end = at[stops]
        # Use the prefix day and six preceding calendar days, at most max_len events.
        earliest = (group[end].astype(np.int64) << 32) + (day[stops] - 6) * SECONDS
        start = np.maximum(np.searchsorted(key, earliest), end - max_len + 1)
    else:
        end = np.full(len(bounds) - 1, -1, dtype=np.int32)
        np.maximum.at(end, group[at], at)
        start = np.maximum(bounds[:-1], end - max_len + 1)
        keep = at >= start[group[at]]
        at, target = at[keep], target[keep]
        groups, inverse, counts = np.unique(group[at], return_inverse=True, return_counts=True)
        start, end = start[groups], end[groups]
    order = np.lexsort((rng.random(len(at)), inverse))
    rank = np.arange(len(at)) - np.repeat(np.cumsum(counts) - counts, counts)
    take = rank < positions
    ix = order[take]
    row, col = inverse[ix], rank[take]
    pos = np.zeros((len(start), positions), dtype=np.int32)
    labels = np.full_like(pos, -1)
    pos[row, col] = at[ix] - start[row]
    labels[row, col] = target[ix]
    return Samples(start, end - start + 1, pos, labels,
                   frame["catalog_cat"].to_numpy()[start])
