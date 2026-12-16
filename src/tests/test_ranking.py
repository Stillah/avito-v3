import json
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from src import evaluate as ev
from src.candgen.factorization import rank_factors
from src.ranking.candidates import generate
from src.ranking.features import QUERY, candidate_pool
from src.ranking.ranker import ranked_lists, select_pool, training_examples

experiment = import_module("src.ranking.scikit-rank")


def test_scoring_below_retrieval_cutoff_and_contact_exclusions():
    events = pl.DataFrame(
        {"user_id": [-2] * 505, "catalog_cat": [1] * 505, "item_id": range(-2, 503)}
    ).cast(pl.Int32)
    groups = events.select(ev.GROUP).unique()
    contacts = events.select(ev.PAIR).filter(pl.col("item_id") == -1)

    def train(users, items, part, category_seed):
        return np.ones((1, 1)), np.arange(-2, 503).reshape(-1, 1)

    ranked = rank_factors(
        events.lazy(), groups, contacts, train, 42, None, return_scores=True
    )
    assert -2 not in ranked["ids"][0].to_list()
    assert -1 not in ranked["observed_ids"][0].to_list()
    pool = candidate_pool(
        groups.with_columns(anchor_item_id=pl.lit(502)),
        ranked,
        groups.with_columns(ids=pl.lit([-2], dtype=pl.List(pl.Int32))),
    )
    assert pool.filter(pl.col("item_id") == -2)["als_score"].item() == -2
    assert pool.filter(pl.col("item_id") == 501)["als_score"].item() == 501


def test_candidate_pool_removes_each_anchor_before_cutoff():
    seeds = pl.DataFrame(
        {"user_id": [-2, -2], "catalog_cat": [1, 1], "anchor_item_id": [0, 1]}
    )
    group = seeds.select(ev.GROUP).unique()
    als = group.with_columns(
        ids=pl.lit(list(range(501))),
        scores=pl.lit(list(range(501, 0, -1))),
        observed_ids=pl.lit([502]),
        observed_scores=pl.lit([-3]),
    )
    recent = group.with_columns(ids=pl.lit([502, 1, 0]))
    frame = candidate_pool(seeds, als, recent)
    for anchor in [0, 1]:
        pool = frame.filter(pl.col("anchor_item_id") == anchor)
        assert pool["item_id"].n_unique() == pool.height == 501
        assert anchor not in pool["item_id"]
        assert pool.filter(pl.col("als_pos") == 500)["item_id"].item() == 500
        assert pool.filter(pl.col("item_id") == 500)["als_score"].item() == 1
        assert pool.filter(pl.col("recent_pos") == 1)["item_id"].item() == 502
        recent_only = pool.filter(pl.col("item_id") == 502)
        assert recent_only["als_score"].item() == -3
        assert recent_only["als_pos"].item() is None
    with pytest.raises(ValueError, match="finite ALS score"):
        candidate_pool(seeds, als.with_columns(observed_ids=pl.lit([503])), recent)
    with pytest.raises(ValueError, match="Regenerate"):
        candidate_pool(seeds, als.drop("observed_ids", "observed_scores"), recent)


@pytest.mark.parametrize("k", [100, 500])
def test_fixed_budget_and_overlap(k):
    frame = pl.DataFrame(
        {
            "user_id": [2] * 501,
            "anchor_item_id": [0] * 501,
            "catalog_cat": [3] * 501,
            "item_id": list(range(1, 502)),
            "prediction": list(range(501)),
            "als_pos": [*range(1, 501), None],
            "recent_pos": [2, *([None] * 499), 1],
        }
    )
    plain = ranked_lists(select_pool(frame, k, hybrid=False))["ids"][0].to_list()
    mixed = ranked_lists(select_pool(frame, k, hybrid=True))["ids"][0].to_list()
    assert plain == list(range(k, 0, -1))
    assert mixed == [501, *range(k - 1, 0, -1)]


def test_disjoint_temporal_labels():
    with pytest.raises(ValueError, match="precede"):
        experiment.run(SimpleNamespace(first_train=-2, first_test=-2, last_test=-1))


def test_session_sources_filter_time_buyer_category_and_contacts():
    from src.candgen import session

    rows = [
        (1, 4, 10, -8),
        (1, 4, 99, -7),  # exclude the buyer's own sessions
        (2, 4, 10, -200),
        (2, 4, 11, -170),
        (2, 4, 11, -160),
        (2, 4, 12, -150),
        (2, 4, 13, -100),
        (2, 4, 14, 0),
        (3, 4, 10, -2000),
        (3, 4, 15, -1),  # session gap
        (2, 5, 16, -60),
    ]
    past = pl.DataFrame(rows, orient="row", schema=[*ev.GROUP, "item_id", ev.TIME])
    past = past.with_columns(pl.col(ev.TIME) * 1_000_000)
    groups = pl.DataFrame({"user_id": [1, 9], "catalog_cat": [4, 4]})
    history = groups.with_columns(ids=pl.Series([[10], [19]]))
    contacts = pl.DataFrame({"user_id": [1], "item_id": [12]})
    out = session.recommend(past.lazy(), groups, contacts, history, 0)
    for name, frame in out.items():
        items = frame.filter(pl.col("user_id") == 1)["ids"][0].to_list()
        assert set(items) == ({10, 11, 13} if name == "session_knn" else {11, 13})
        assert len(items) == len(set(items))
        assert not len(frame.filter(pl.col("user_id") == 9)["ids"][0])
    assert out["covisitation"].filter(pl.col("user_id") == 1)["ids"][0][0] == 11


def test_merge_session_lists_and_raw_als_score():
    seeds = pl.DataFrame({"user_id": [1], "catalog_cat": [4], "anchor_item_id": [10]})
    group = seeds.select(ev.GROUP)
    ranks = group.with_columns(
        ids=pl.lit([10, 22]),
        scores=pl.lit([2.0, 1.0]),
        observed_ids=pl.lit([11, 12]),
        observed_scores=pl.lit([0.2, -0.5]),
    )
    knn = group.with_columns(ids=pl.lit([10, 12, 11]), scores=pl.lit([4.0, 3.0, 2.0]))
    cv = group.with_columns(ids=pl.lit([22, 11]), scores=pl.lit([0.5, 0.25]))
    pool = candidate_pool(
        seeds,
        ranks,
        group.with_columns(ids=pl.lit([10, 11])),
        {"session_knn": knn, "covisitation": cv},
    ).sort("item_id")
    assert pool["item_id"].to_list() == [11, 12, 22]
    assert pool["als_score"].to_list() == pytest.approx([0.2, -0.5, 1])
    assert pool["session_knn_pos"].to_list() == [2, 1, None]
    assert pool["covisitation_pos"].to_list() == [2, None, 1]
    assert pool["recent_pos"].to_list() == [1, None, None]


def test_scikit_rank_pipeline(tmp_path):
    import torch

    cache = tmp_path / "cache"
    buyers = list(range(-5, 5))
    listings = list(range(-7, 12))
    cat = pl.DataFrame(
        {
            "item_id": listings,
            "microcat_id": [1] * len(listings),
            "location_id": [i % 4 for i in listings],
            "region_id": [1] * len(listings),
        }
    )
    cat.cast(pl.Int32).write_parquet(tmp_path / "catalog.parquet")
    events = [
        (user, user + j, "view", day * ev.DAY - (5 - j) * 1_000_000)
        for day in range(-9, 1)
        for user in buyers
        for j in range(5)
    ]
    events.extend(
        [
            (-5, -4, "favorite", -2 * ev.DAY - 1),
            (-5, -3, "first_text_message", -8 * ev.DAY),
        ]
    )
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
    args = SimpleNamespace(
        data=tmp_path,
        cache=cache,
        candidates=tmp_path / "candidates",
        output=tmp_path / "results",
        first_train=-3,
        first_test=-1,
        last_test=-1,
        epochs=1,
        limit=0,
        history_start=-10,
        prepare_days=None,
        prepared=None,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    for day in (-3, -2, -1):
        generate(cache, day, args.candidates, limit=0, first_day=-10, multi_source=True)
    features, _, _, _, truth = experiment.make_fold(args, -2)
    assert not features.select(QUERY + ["item_id"]).is_duplicated().any()
    assert np.isfinite(features.select(experiment.FEATURES).to_numpy()).all()
    assert "als_score" in experiment.FEATURES
    scores = pl.read_parquet(args.candidates / "als_-2.parquet")
    raw = (
        scores.select(*ev.GROUP, "ids", "scores")
        .explode("ids", "scores")
        .rename({"ids": "item_id"})
    )
    joined = features.join(raw, on=[*ev.GROUP, "item_id"])
    assert joined.height == features.height
    np.testing.assert_array_equal(joined["als_score"], joined["scores"])
    assert features.filter(
        (pl.col("user_id") == -5) & (pl.col("item_id") == -3)
    ).is_empty()
    # The favorite happened after the day -3 cutoff and before the day -2 cutoff.
    assert features["saved"].max() == 1
    before, *_ = experiment.make_fold(args, -3)
    assert before["saved"].max() == 0
    examples = training_examples(features, truth, -2)
    assert examples["label"].sum() > 0
    assert not set(examples["qid"]) & set(training_examples(features, truth, -3)["qid"])
    experiment.run(args)
    folder = args.output
    metadata = json.loads((folder / "experiment.json").read_text())
    assert metadata["training_device"] == args.device
    assert metadata["parameters"]["features"] == experiment.FEATURES
    assert metadata["ranker"] == "DCNv2"
    assert (folder / "ranker.pkl").is_file()
    for name in (
        "als",
        "session_knn",
        "covisitation",
        "recent",
        "fusion",
        "hybrid",
        "combined",
    ):
        report = json.loads((folder / name / "summary.json").read_text())
        assert report["scored"] == len(buyers) * 5
        if name in ("als", "hybrid", "combined"):
            assert report["daily_mean"]["recall_at_100"] == 1
            assert report["daily_mean"]["ndcg_at_10"] > 0
