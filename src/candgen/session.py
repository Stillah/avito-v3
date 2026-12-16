"""Session neighbours and time-weighted co-visitation in a pre-cutoff view window."""

from collections import defaultdict

import numpy as np
import polars as pl

from src.evaluate import GROUP, TIME

SOURCES = ("session_knn", "covisitation")
SOURCE_K = 100
MAX_CONTEXT = 10
MAX_POSTINGS = 400
NEIGHBORS = 100
SESSION_SIZE = 32


def session_rows(past, cutoff):
    """Split by buyer, category and 30-minute gaps, then bound very long sessions."""
    frame = (
        past.filter(pl.col(TIME) < cutoff)
        .select(*GROUP, "item_id", TIME)
        .sort(*GROUP, TIME, "item_id")
        .collect(engine="streaming")
    )
    if not frame.height:
        raise ValueError("Expected at least one historical view")
    start = np.zeros(frame.height, dtype=bool)
    start[0] = True
    for col in GROUP:
        x = frame[col].to_numpy()
        start[1:] |= x[1:] != x[:-1]
    start[1:] |= np.diff(frame[TIME].to_numpy()) > 1_800_000_000
    idx = np.arange(frame.height, dtype=np.int32)
    offset = idx - np.maximum.accumulate(np.where(start, idx, 0))
    session = np.cumsum(offset % SESSION_SIZE == 0, dtype=np.int32) - 1
    return frame.with_columns(session=pl.Series(session)).unique(
        ["session", "item_id"], keep="last", maintain_order=True
    )


def _expand(bounds, sessions):
    """Flat row indices and parent indices for variable-length session segments."""
    lengths = bounds[sessions + 1] - bounds[sessions]
    parent = np.repeat(np.arange(len(sessions)), lengths)
    rows = (
        np.arange(len(parent))
        + (bounds[sessions] - (np.cumsum(lengths) - lengths))[parent]
    )
    return rows, parent


def _rank(ids, votes, blocked):
    if not len(ids):
        return [], []
    unique, inv = np.unique(ids, return_inverse=True)
    scores = np.bincount(inv, weights=votes)
    if blocked:
        scores[np.isin(unique, blocked)] = 0
    order = np.argsort(-scores, kind="stable")[: SOURCE_K + 1]
    keep = order[scores[order] > 0]
    return unique[keep].tolist(), scores[keep].tolist()


class SessionIndex:
    def __init__(self, past, cutoff):
        frame = session_rows(past, cutoff)
        self.uid = frame["user_id"].to_numpy()
        self.items = frame["item_id"].to_numpy()
        self.age = ((cutoff - frame[TIME].to_numpy()) / 1_000_000).astype(np.float32)
        self.session = frame["session"].to_numpy()
        self.bounds = np.r_[0, np.flatnonzero(np.diff(self.session)) + 1, len(frame)]
        # Catalog item IDs identify one microcategory, so a matching item also
        # fixes the category of its whole session.
        self.order = np.argsort(self.items, kind="stable").astype(np.int32)
        self.sorted_items = self.items[self.order]

    def query(self, uid, context, blocked):
        """Vote with similar sessions and, separately, time-local pairs."""
        positions, weights = [], []
        for i, item in enumerate(context[:MAX_CONTEXT]):
            a = np.searchsorted(self.sorted_items, np.int32(item))
            b = np.searchsorted(self.sorted_items, np.int32(item), side="right")
            pos = self.order[a:b]
            pos = pos[self.uid[pos] != uid]
            if not len(pos):
                continue
            if len(pos) > MAX_POSTINGS:
                pos = pos[np.argsort(self.age[pos], kind="stable")[:MAX_POSTINGS]]
            positions.append(pos)
            weights.append(0.8**i * np.exp2(-self.age[pos] / 172800))
        if not positions:
            return ([], []), ([], [])
        pos = np.concatenate(positions)
        weight = np.concatenate(weights)
        matched = self.session[pos]

        # Recency-weighted overlap with binary sessions, normalized by their
        # length. Query norm is constant for a given buyer/category.
        sessions, inv = np.unique(matched, return_inverse=True)
        similarity = np.bincount(inv, weights=weight)
        similarity /= np.sqrt(self.bounds[sessions + 1] - self.bounds[sessions])
        best = np.argsort(-similarity, kind="stable")[:NEIGHBORS]
        rows, parent = _expand(self.bounds, sessions[best])
        knn = _rank(self.items[rows], similarity[best][parent], blocked)

        # Each distinct context item votes for OTHER items in its matching
        # sessions. Later views receive more weight, time half-life 10 min.
        rows, parent = _expand(self.bounds, matched)
        src = pos[parent]
        gap = self.age[src] - self.age[rows]
        votes = weight[parent] * np.exp2(-np.abs(gap) / 600)
        votes[gap < 0] *= 0.65
        votes[rows == src] = 0
        covisit = _rank(self.items[rows], votes, blocked)
        return knn, covisit


def recommend(past, groups, contacts, history, cutoff):
    index = SessionIndex(past, cutoff)
    excluded = dict(contacts.group_by("user_id").agg("item_id").iter_rows())
    output = defaultdict(list)
    for uid, cat, ids in (
        groups.join(history, on=GROUP, how="left").select(*GROUP, "ids").iter_rows()
    ):
        lists = index.query(uid, ids or [], excluded.get(uid, []))
        for name, (items, scores) in zip(SOURCES, lists, strict=True):
            output[name].append((uid, cat, items, scores))
    schema = {
        "user_id": pl.Int32,
        "catalog_cat": pl.Int32,
        "ids": pl.List(pl.Int32),
        "scores": pl.List(pl.Float32),
    }
    return {
        name: pl.DataFrame(output[name], schema=schema, orient="row")
        for name in SOURCES
    }
