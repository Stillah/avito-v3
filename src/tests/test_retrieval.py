import numpy as np
import polars as pl
import pytest

from src import evaluate as ev
from src.candgen import intent, retrieval_data as rd, temporal


def test_no_self_votes_and_only_pre_cutoff_data(tmp_path):
    events = [(1, 11, -100), (1, 12, -90), (1, 13, -40), (2, 11, -55), (2, 14, -50),
              (2, 15, -45), (3, 11, -70), (3, 16, -30), (3, 17, 0), (1, 18, 5)]
    window = (pl.DataFrame(events, schema={"user_id": pl.Int32, "item_id": pl.Int32,
                                           ev.TIME: pl.Int64}, orient="row")
              .with_columns(pl.lit("view").alias("event_type"),
                            pl.lit(8, dtype=pl.Int32).alias("catalog_cat"),
                            pl.col(ev.TIME) * 1_000_000).lazy())
    groups = pl.DataFrame({"user_id": [1], "catalog_cat": [8]}).cast(pl.Int32)
    contacts = pl.DataFrame({"user_id": [1, 1], "item_id": [12, 15]}).cast(pl.Int32)
    catalog = tmp_path / "catalog.parquet"
    pl.DataFrame({"item_id": range(11, 19), "microcat_id": [8]*8,
                  "location_id": [5]*8, "region_id": [6]*8}).cast(pl.Int32).write_parquet(catalog)
    preds = temporal.recommend(window, groups, contacts, catalog, 0)
    for name in temporal.SOURCES:
        found = preds[name]["ids"][0].to_list()
        assert {14, 16}.issubset(found)
        assert set(found).isdisjoint({12, 15, 17, 18})
        if name != "local_trend":
            assert 13 not in found
    revisit, person, buyer = intent.buyer_history(window, groups, contacts, 0)
    assert revisit["ids"][0].to_list() == [13, 11]
    assert person.filter(pl.col("item_id") == 13)["dwell_censored"].item()
    assert person.filter(pl.col("item_id") == 11)["dwell_last"].item() == pytest.approx(np.log1p(10) / 5)
    geo, profile = intent.listing_profiles(window, catalog, 0)
    assert set(profile["item_id"]).isdisjoint({17, 18})
    seeds = groups.with_columns(anchor_item_id=pl.lit(11), anchor_view_offset_us=pl.lit(-100_000_000),
                                 anchor_loc=pl.lit(5), anchor_region=pl.lit(6)).with_row_index("query")
    sources = {name: preds["neighbor"] for name in rd.CHANNELS}
    sources.update(recent=revisit, revisit=revisit,
                   ppr=preds["neighbor"].with_columns(anchor_item_id=pl.lit(11)))
    pool = rd.merge(seeds, sources)
    assert sorted(pool["item_id"].to_list()) == [13, 14, 16]
    locations = intent.location_profiles(person, geo, 0)
    features, columns = rd.enrich(pool, buyer, person, geo.join(profile, on="item_id"), locations)
    assert not set(rd.LABELS).intersection(columns)
    assert np.isfinite(features.select(columns).to_numpy()).all()
    truth = groups.with_columns(item_id=pl.lit(14)).vstack(groups.with_columns(item_id=pl.lit(11)))
    train = rd.training_rows(pool, seeds, truth)
    assert train["n_targets"].to_list() == [1] * 3
    assert train.filter(pl.col("hit") == 1)["item_id"].to_list() == [14]
    _, train_columns = rd.enrich(train, buyer, person, geo.join(profile, on="item_id"), locations)
    assert train_columns == columns


def test_never_train_on_held_out_labels():
    with pytest.raises(ValueError, match="evaluation"):
        rd.prepare(None, None, None, None, -5, True)


def test_retrieval_utility_and_exact_top100():
    import torch
    from src.candgen.learned import top_lists, utility
    from src.metrics import IDEAL

    values = utility(torch.tensor([0., 1., 1., 1.]), torch.tensor([3., 1., 2., 12.]))
    np.testing.assert_allclose(values[:, 0], [0, 1, 1 / IDEAL[2], 1 / IDEAL[10]], rtol=1e-6)
    np.testing.assert_allclose(values[:, 1], [0, 1, 0.5, 1/12], rtol=1e-6)
    scores = pl.DataFrame({"item_id": range(-300, 300)}).with_columns(
        query=pl.lit(0), user_id=pl.lit(42), catalog_cat=pl.lit(-4), anchor_item_id=pl.lit(502),
        recall=pl.col("item_id"), gain=-pl.col("item_id"))
    candidates, ordered = top_lists(scores)
    assert candidates["ids"][0].to_list() == list(range(299, -201, -1))
    assert ordered["ids"][0].to_list() == list(range(200, 300))


def test_retrieval_training_cutoff():
    from src.candgen.learned import run
    for train, test in [([-6], [-6]), ([-6], [-7]), ([-5], [-1])]:
        with pytest.raises(ValueError, match="precede"):
            run(None, None, train, test, "cpu", None, 1, 42)


def test_revisit_session_boundaries_and_exclusions(tmp_path):
    import torch
    from src.candgen import revisit_data, revisit
    cat = tmp_path / "catalog.parquet"
    pl.DataFrame({"item_id": [-4, 1, 2, 3], "microcat_id": [2]*4,
                  "region_id": [1]*4, "location_id": [5]*4}).cast(pl.Int32).write_parquet(cat)
    frame = pl.DataFrame({"user_id": [-8]*5, "catalog_cat": [2]*5, "item_id": [-4, 2, 1, -4, 3],
                          "event_type": ["view", "view", "view", "favorite", "view"],
                          ev.TIME: [-2*ev.DAY, -25_000_000, -20_000_000, -10_000_000, 0]},
                         schema_overrides={"item_id": pl.Int32, "user_id": pl.Int32, "catalog_cat": pl.Int32})
    groups = frame.select(ev.GROUP).unique()
    blocked = frame.filter(pl.col("item_id") == 1).select(ev.PAIR)
    data, columns = revisit_data.features(frame.lazy(), groups, blocked, cat, frame.lazy(), 0)
    data = data.sort("rank")
    assert data["item_id"].to_list() == [-4, 2]
    assert data["continued"].to_list() == [1.0, 0.0]
    assert data["saved"].to_list() == [1.0, 0.0]
    assert not set(columns).intersection({"hit", "targets", "anchors", "user_id"})
    assert revisit.boundaries(data).tolist() == [[0, 2]]
    x = torch.zeros((1, 4, len(columns)))
    mask = torch.tensor([[True, True, False, False]])
    model = revisit.Revisit(len(columns)).eval()
    with torch.no_grad():
        old = model(x, mask)
        x[:, 2:] += 10
        torch.testing.assert_close(model(x, mask)[:, :2], old[:, :2])


def test_revisit_replacement_keeps_unseen_and_excludes_anchor():
    from src.candgen.revisit import combine
    base = pl.DataFrame({"user_id": [1], "catalog_cat": [2], "anchor_item_id": [4],
                         "ids": [[5, 10, 6, 11]]})
    repeats = base.select(ev.GROUP).with_columns(ids=pl.lit([4, 6, 1, 5]))
    assert combine(base, repeats)["ids"][0].to_list() == [6, 10, 1, 11]


def test_revisit_inputs_independent_of_other_labels(tmp_path):
    from src.candgen import revisit_data
    catalog = tmp_path / "catalog.parquet"
    pl.DataFrame({"item_id": [1, 2, 3], "microcat_id": [2, 2, 9],
                  "region_id": [1]*3, "location_id": [5]*3}).cast(pl.Int32).write_parquet(catalog)
    frame = pl.DataFrame({"user_id": [-8]*4, "catalog_cat": [2, 9, 2, 2], "item_id": [1, 3, 2, 1],
                          "event_type": ["view"]*4, ev.TIME: [-100_000_000, -50_000_000, -20_000_000, -1]},
                         schema_overrides={"item_id": pl.Int32, "user_id": pl.Int32, "catalog_cat": pl.Int32})
    groups = frame.select(ev.GROUP).unique()
    contacts = frame.head(0).select(ev.PAIR)
    def features(selected):
        result, columns = revisit_data.features(frame.lazy(), selected, contacts, catalog, frame.lazy(), 0)
        return result.filter(pl.col("catalog_cat") == 2).sort("rank").select(columns)
    assert features(groups).equals(features(groups.filter(pl.col("catalog_cat") == 2)))
