import json
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from src import evaluate as ev
from src.candgen.factorization import _top_indices
from src.ranking import blend, ppr_candidates
from src.ranking.candidates import generate
from src.ranking.features import PPR_FEATURES, QUERY, candidate_pool

experiment = import_module("src.ranking.scikit-rank")


def test_grid_recall_matches_individual_rankings():
    # Partially overlapping sources with many tied ranks around position 100.
    lists = [
        list(range(-60, 120)),
        list(range(90, -110, -1)),
        [90, 92, 99, -92],
        list(range(130, 36, -1)),
        list(range(-135, -80)),
    ]
    ids, ranks = blend.positions(10, lists)
    assert 10 not in ids
    assert ranks[0, np.searchsorted(ids, 11)] == 71
    hits = ids % 3 == 0
    configs = list(blend.policies().values())
    found = blend.Blend(configs).recalls(ranks, hits, hits.sum())
    for cfg, actual in zip(configs, found):
        row = blend.Blend([cfg]).scores(ranks)[0]
        top = _top_indices(row, 100)
        expected = hits[top[row[top] > 0]].sum() / hits.sum()
        assert actual == pytest.approx(expected)


def test_anchor_alignment_short_lists_and_unscored_als():
    seeds = pl.DataFrame(
        {"user_id": [1, 1], "catalog_cat": [3, 3], "anchor_item_id": [2, 1]}
    ).cast(pl.Int32)
    groups = seeds.select(ev.GROUP).unique()

    def ids(values):
        return pl.lit(values, dtype=pl.List(pl.Int32))

    def scores(values):
        return pl.lit(values, dtype=pl.List(pl.Float32))

    als = groups.with_columns(
        ids=ids([1, 2]),
        scores=scores([0.2, 0.1]),
        observed_ids=ids([]),
        observed_scores=scores([]),
    )
    recent = groups.with_columns(ids=ids([2, 1]))
    empty = groups.with_columns(ids=ids([]), scores=scores([]))
    ppr = seeds.reverse().with_columns(
        ids=pl.Series([[-4], [5]], dtype=pl.List(pl.Int32)),
        scores=pl.Series([[0.1], [0.3]], dtype=pl.List(pl.Float32)),
    )
    frames = {
        "als": als,
        "recent": recent,
        "ppr": ppr,
        "session_knn": empty,
        "covisitation": empty,
    }
    chosen = blend.retrieve(seeds, frames, blend.policies()["ppr10_als"])
    assert chosen["ids"].to_list() == [[5, 1], [-4, 2]]
    no_history = blend.retrieve(
        seeds, dict(frames, recent=recent.head(0)), blend.policies()["recent20_als"]
    )
    assert no_history["ids"].to_list() == [[1], [2]]
    pool = candidate_pool(seeds, als, recent, frames, selected=chosen, ppr=ppr)
    assert pool.height == 4
    extra = pool.filter(pl.col("als_score_missing")).sort("item_id")
    assert extra["item_id"].to_list() == [-4, 5]
    assert extra["ppr_score"].to_list() == pytest.approx([0.1, 0.3])
    assert extra["als_score"].to_list() == [0.0, 0.0]
    assert extra["ppr_pos"].to_list() == [1, 1]
    assert experiment.check_membership(seeds, chosen, chosen).height == 2
    with pytest.raises(ValueError, match="changed"):
        experiment.check_membership(seeds, chosen.with_columns(ids=ids([100])), chosen)
    with pytest.raises(ValueError, match="Mismatched"):
        blend.retrieve(seeds, dict(frames, ppr=ppr.head(1)), blend.policies()["als"])


def test_selection_rejects_test_days(tmp_path):
    with pytest.raises(ValueError, match="precede"):
        blend.select(None, None, tmp_path, [-6, -5])


def test_prepare_selected_features_and_rerank(tmp_path):
    cache = tmp_path / "cache"
    cat = pl.DataFrame(
        {
            "item_id": range(20),
            "microcat_id": [1] * 20,
            "location_id": range(20),
            "region_id": [3] * 20,
        }
    )
    cat.cast(pl.Int32).write_parquet(tmp_path / "catalog.parquet")
    events = [
        (user, user + j, "view", day * ev.DAY - (6 - j) * 1_000_000)
        for day in range(-14, 1)
        for user in range(10)
        for j in range(5)
    ]
    pl.DataFrame(
        events,
        orient="row",
        schema={
            "user_id": pl.Int32,
            "item_id": pl.Int32,
            "event_type": pl.String,
            ev.TIME: pl.Int64,
        },
    ).write_parquet(tmp_path / "history.parquet")
    ev.prepare(tmp_path, cache)
    root = tmp_path / "sources"
    for day in [-7, -6, -5]:
        generate(cache, day, root, limit=0, multi_source=True)
        ppr_candidates.generate(cache, day, root, limit=0, device="cpu")
    blend.select(cache, root, tmp_path, [-6], limit=0)
    args = SimpleNamespace(
        data=tmp_path,
        cache=cache,
        candidates=root,
        selection=tmp_path / "selection.json",
        output=tmp_path / "results",
        first_train=-7,
        first_test=-5,
        last_test=-5,
        history_start=-28,
        epochs=1,
        limit=0,
        prepare_days=None,
        prepared=None,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    experiment.run(args)
    summary = json.loads((args.output / "experiment.json").read_text())
    assert summary["training_device"] == args.device
    assert summary["parameters"]["features"] == PPR_FEATURES
    assert all(fold["ppr_matches"] > 0 for fold in summary["folds"])
    before, after = [
        pl.read_parquet(args.output / f"{name}_day-5.parquet")
        for name in ("retrieval", "reranked")
    ]
    assert experiment.check_membership(before.select(QUERY), after, before).height == 50
