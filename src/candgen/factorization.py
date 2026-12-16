"""Shared per-category matrix construction and exact factor retrieval."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import polars as pl

from src.metrics import MAX_K


def _top_indices(scores, k):
    """Top k by descending score, resolving ties by ascending signed item ID."""
    k = min(k, len(scores))
    if not k:
        return np.empty(0, dtype=np.intp)
    threshold = np.partition(scores, -k)[-k]
    above = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)[: k - len(above)]
    chosen = np.concatenate((above, tied))
    chosen = chosen[np.isfinite(scores[chosen])]
    return chosen[np.argsort(-scores[chosen], kind="stable")]


def top_items(scores, item_ids, k=101):
    return item_ids[_top_indices(scores, k)]


def rank_factors(
    events,
    groups,
    contacts,
    train,
    seed,
    timings,
    *,
    return_scores=False,
    score_items=None,
):
    """Use dense indices only within a category and return signed catalog IDs."""
    inference = 0.0
    parts = defaultdict(list)
    start = perf_counter()
    for chunk in events.collect_batches(chunk_size=500_000, engine="streaming"):
        for key, frame in chunk.partition_by(
            "catalog_cat", include_key=False, as_dict=True
        ).items():
            parts[key].append(frame)
    excluded = dict(contacts.group_by("user_id").agg("item_id").iter_rows())
    schema = {"user_id": pl.Int32, "catalog_cat": pl.Int32, "ids": pl.List(pl.Int32)}
    if return_scores:
        schema["scores"] = pl.List(pl.Float32)
        schema["observed_ids"] = pl.List(pl.Int32)
        schema["observed_scores"] = pl.List(pl.Float32)
    output = []
    for (cat,), queries in groups.sort("user_id").group_by("catalog_cat"):
        part = pl.concat(parts.pop((cat,)))
        if "weight" in part.columns:
            part = part.group_by("user_id", "item_id").agg(pl.col("weight").sum())
        else:
            part = part.unique()
        part = part.sort("user_id", "item_id")
        user_ids, users = np.unique(part["user_id"].to_numpy(), return_inverse=True)
        item_ids, items = np.unique(part["item_id"].to_numpy(), return_inverse=True)
        p, q = train(users, items, part, [seed, cat & 0xFFFFFFFF])
        if return_scores:
            # Capture the columns of previously interacted listings before discarding
            # the row-sorted sparse pairs. Recent candidates can fall below top K.
            observed = {}
            for uid in queries["user_id"].to_list():
                u = np.searchsorted(user_ids, uid)
                left, right = np.searchsorted(users, [u, u + 1])
                cols = items[left:right].copy()
                if score_items is not None:
                    # Also score external candidates before discarding the factors.
                    extra = np.asarray(
                        score_items.get((uid, cat), []), dtype=item_ids.dtype
                    )
                    idx = np.searchsorted(item_ids, extra)
                    if (idx == len(item_ids)).any() or not np.array_equal(
                        item_ids[idx], extra
                    ):
                        raise ValueError(
                            "External candidate is outside the ALS inventory"
                        )
                    cols = np.union1d(cols, idx)
                observed[uid] = cols
        del part, users, items
        inference_start = perf_counter()
        # Every queried buyer has at least the seed view in this category.
        rows = []
        for batch in queries.iter_slices(64):
            buyers = batch["user_id"].to_numpy()
            scores = p[np.searchsorted(user_ids, buyers)] @ q.T
            for uid, row in zip(buyers.tolist(), scores):
                if uid in excluded:
                    blocked = np.asarray(excluded[uid], dtype=item_ids.dtype)
                    indices = np.searchsorted(item_ids, blocked).clip(
                        max=len(item_ids) - 1
                    )
                    row[indices[item_ids[indices] == blocked]] = -np.inf
                top = _top_indices(row, MAX_K + 1)
                result = (uid, cat, item_ids[top].tolist())
                if return_scores:
                    cols = observed[uid]
                    cols = cols[np.isfinite(row[cols])]
                    result += (
                        row[top].tolist(),
                        item_ids[cols].tolist(),
                        row[cols].tolist(),
                    )
                rows.append(result)
            if len(rows) >= 4096:
                output.append(pl.DataFrame(rows, orient="row", schema=schema))
                rows.clear()
        if rows:
            output.append(pl.DataFrame(rows, orient="row", schema=schema))
        inference += perf_counter() - inference_start
        del p, q, scores
    if timings is not None:
        timings.update(
            training_seconds=perf_counter() - start - inference,
            inference_seconds=inference,
        )
    return pl.concat(output) if output else pl.DataFrame(schema=schema)
