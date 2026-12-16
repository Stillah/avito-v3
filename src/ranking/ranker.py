"""Fit DCNv2 and rerank fixed candidate sets within each request."""

import numpy as np
import polars as pl

from src.evaluate import GROUP
from src.ranking.features import FEATURES, QUERY

c = pl.col
CONFIG = {
    "hidden_units": [64, 32],
    "cross_layers": 2,
    "loss": "listwise",
    "lr": 0.002,
    "batch_size": 8192,
    "weight_decay": 0.0001,
    "grad_clip_norm": 2.0,
    "normalize_numeric": False,
    "random_state": 42,
    "chunk_rows": 1_000_000,
}


def training_examples(features, truth, day, *, columns=FEATURES):
    """Construct binary within-query labels. Every group is unique across days."""
    keys = [*GROUP, "item_id"]
    positive = (
        truth.select(keys).unique().with_columns(label=pl.lit(1, dtype=pl.Float32))
    )
    examples = features.join(positive, on=keys, how="left").with_columns(
        c("label").fill_null(0)
    )
    # A list with no hit has zero weight under the listwise objective.
    return (
        examples.filter(c("label").max().over("query") > 0)
        .select(*columns, "label", qid=c("query").cast(pl.Int64) + (-day) * 2**32)
        .sort("qid", maintain_order=True)
    )


def fit_ranker(training, epochs=6, device="cuda", *, columns=FEATURES):
    from scikit_rank import DCNRanker

    model = DCNRanker(
        **CONFIG,
        epochs=epochs,
        num_features=columns,
        cat_features=[],
        accelerator_config={"cpu": device == "cpu"},
    )
    model.fit(training, y="label", group="qid")
    return model


def score_pool(model, features, *, columns=FEATURES):
    """Compute each score once, with no query identifiers or labels as inputs."""
    if features.is_empty():
        return features.select(*QUERY, "item_id", "als_pos", "recent_pos").with_columns(
            prediction=pl.lit(None, dtype=pl.Float32)
        )
    scores = np.asarray(model.predict(features.select(columns).lazy())).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite reranking scores")
    return features.select(*QUERY, "item_id", "als_pos", "recent_pos").with_columns(
        prediction=pl.Series(scores)
    )


def select_pool(scored, k, *, hybrid):
    """Use ALS top K or reserve up to 20% for recent views, refilling from ALS."""
    if not hybrid:
        return scored.filter(c("als_pos") <= k)
    reserved = (c("recent_pos") <= k // 5).fill_null(False)
    # Recent and ALS overlaps consume just one slot. Other rows keep ALS order.
    return (
        scored.filter(reserved | (c("als_pos") <= k))
        .with_columns(priority=pl.when(reserved).then(0).otherwise(c("als_pos")))
        .sort("priority", "item_id")
        .filter(c("item_id").cum_count().over(QUERY) <= k)
    )


def ranked_lists(pool):
    return (
        pool.sort(
            ["prediction", "als_pos", "item_id"],
            descending=[True, False, False],
            nulls_last=True,
        )
        .group_by(QUERY)
        .agg(ids=c("item_id").head(500))
    )
