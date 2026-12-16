import numpy as np
import polars as pl
import pytest

from src import evaluate as ev
from src.candgen import peers


def test_separate_clocks_and_eligibility():
    rows = [
        (-1, 1, -30), (-1, -2, -20), (-1, 9, -10),
        (2, 1, -50), (2, -2, -40), (2, 4, -30), (2, 6, -60), (2, 7, -80),
        (2, 10, 0), (3, 99, -50), (3, 1, 0), (4, -2, -10), (4, 4, -2),
    ]
    window = (pl.DataFrame(rows, schema={"user_id": pl.Int32, "item_id": pl.Int32, ev.TIME: pl.Int64},
                           orient="row")
              .with_columns(event_type=pl.lit("view"), catalog_cat=pl.lit(-3),
                            **{ev.TIME: pl.col(ev.TIME)*1_000_000}).lazy())
    groups = pl.DataFrame({"user_id": [-1], "catalog_cat": [-3]}).cast(pl.Int32)
    blocked = pl.DataFrame({"user_id": [-1], "item_id": [6]}).cast(pl.Int32)
    rows, = peers.paths(window, groups, blocked, 0)
    assert set(rows["item_id"]) == {1, -2, 4, 7}
    assert np.isfinite(rows.select(peers.FIELDS).to_numpy()).all()
    assert rows["peer_vote"].is_sorted(descending=True)
    tail = rows.filter(pl.col("item_id") == 4)
    before = rows.filter(pl.col("item_id") == 7)
    assert tail["peer_after"].item() == pytest.approx(1.)
    assert tail["peer_count"].item() == pytest.approx(np.log(3))
    assert before["peer_after"].item() == 0.
    assert before["peer_before"].item() == 1.
    assert not list(peers.paths(window, groups, blocked, 0, limit=0))


def test_list_loss_and_tail_sampling():
    import torch
    from src.candgen.path_model import list_loss
    scores = torch.tensor([0., 0., 0., 90., 90.], requires_grad=True)
    labels = torch.tensor([1., 0., 0., 0., .5])
    groups = torch.tensor([0, 0, 0, 1, 1])
    weights = torch.tensor([1., 1., 8., 1., 1.])
    loss = list_loss(scores, labels, weights, groups, 2)
    assert loss.item() == pytest.approx((np.log(10) + .5 * np.log(2)) / 2, abs=1e-5)
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[0] < 0 and scores.grad[2] > scores.grad[1] > 0


def test_context_does_not_depend_on_tail_sampling():
    from src.candgen.path_model import context
    data = pl.DataFrame({
        "query": [1, 1, 1, 1, 2], "item_id": [2, 1, 3, 4, 5],
        "revisit_rank": [.8, .9, .6, .2, .0], "has_favorite": [1., 0., 1., 1., 0.],
        "past_views": [1., 1., 3., 9., 0.], "past_days": [.1, .1, .3, .5, 0.],
        "dwell_max": [2., 2., 3., 8., 0.], "last_save_age": [.2, 0., .4, .3, 0.],
        "same_region": [1., 0., 1., 1., 0.],
    }).with_columns(pl.col("revisit_rank").cast(pl.Float32))
    mask = pl.col("item_id") != 4
    full = context(data)
    assert full.filter(mask).equals(context(data.filter(mask)))
    assert full["item_id"].to_list() == data["item_id"].to_list()
    assert full["saved_order"].to_list()[:3] == [1., 0., 2.]
    assert full["latest_saved"].to_list()[:3] == [True, False, False]


def test_habit_rates_use_only_completed_days():
    from src.candgen.habits import profiles
    events = pl.DataFrame({
        "user_id": [1]*7, "catalog_cat": [2, 2, 2, 2, None, 2, 2],
        "item_id": [1, 1, 1, 2, 7, 3, 2],
        "event_type": ["view", "favorite", "view", "view", "view", "view", "view"],
        ev.TIME: [-3*ev.DAY, -3*ev.DAY+5, -2*ev.DAY, -20_000_000, -18_000_000, -1, 0],
    })
    groups = events.head(1).select(ev.GROUP)
    users, items = profiles(events, groups, 0)
    assert users["favorite_propensity"].item() == pytest.approx(1.5/7)
    assert users["revisit_propensity"].item() == pytest.approx(1.5/7)
    assert items.filter(pl.col("item_id") == 2)["short_dwell"].item() == 1.
    assert items.filter(pl.col("item_id") == 3)["final_action"].item() == 1.
    assert 7 not in items["item_id"]
    early_users, early_items = profiles(events.head(6), groups, 0)
    assert early_users.equals(users)
    assert early_items.sort(ev.PAIR).equals(items.sort(ev.PAIR))
