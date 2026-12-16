import numpy as np
import polars as pl
import pytest
import torch
from scipy.sparse import csr_matrix

from src import evaluate as ev
from src.candgen import ppr
from src.scripts.ppr import compare
from src.tests.test_evaluation import cache


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_walk_matches_direct_pagerank_solution(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    weights = np.array([[2, 1, 0, 0], [1, 0, 4, 0], [0, 2, 0, 1]], dtype=np.float32)
    query = np.array([[0.5, 0.5, 0, 0], [0, 0.25, 0, 0.75]], dtype=np.float32).T
    restart = 0.35
    buyer_to_item = weights / weights.sum(axis=1, keepdims=True)
    item_to_buyer = weights.T / weights.sum(axis=0)[:, None]
    walk = item_to_buyer @ buyer_to_item
    expected = np.linalg.solve(np.eye(4) - (1 - restart) * walk.T, restart * query)
    state = ppr._walk(ppr._transition(csr_matrix(weights.T), device),
                      ppr._transition(csr_matrix(weights), device),
                      torch.from_numpy(query.copy()).to(device), restart, 40).cpu().numpy()
    np.testing.assert_allclose(state.sum(axis=0), 1, atol=1e-6)
    np.testing.assert_allclose(state, expected, atol=1e-6)


def test_anchor_order_filters_and_temporal_window(cache):
    seeds, window, _, _, contacts = ev.fold_inputs(cache, -1, 0, 7)
    raw = ppr.recommend(window, seeds, contacts, cutoff=-ev.DAY, batch_size=1)[0]
    ev.validate(raw, window, contacts)
    assert raw.height == seeds.height
    recs = {(u, a): ids for u, _, a, ids, scores in raw.iter_rows()}
    # Item 3 was messaged before the window. Item 4 was messaged at the cutoff.
    assert set(recs[-2, -1]) == {2, 4, 6}
    # The buyer's last views of 2 and 5 preceded the six-hour request window.
    assert set(recs) == {(-2, -1), (12, 2)}
    assert 3 in recs[12, 2]  # other buyer, reached over two graph steps


def test_weighted_restart_signed_ties_and_penalty():
    events = pl.DataFrame({
        "catalog_cat": [9] * 7, "user_id": [-2] * 7,
        "item_id": [0, -3, 5, 6, 6, 7, 8],
        "event_type": ["view", "view", "view", "view", "view", "favorite", "view"],
        ev.TIME: [-ev.DAY] * 6 + [0],
    }).lazy()
    request = pl.DataFrame({"user_id": [-2], "catalog_cat": [9], "anchor_item_id": [0]})
    contacts = pl.DataFrame(schema={"user_id": pl.Int32, "item_id": pl.Int32})
    result = ppr.recommend(events, request, contacts, cutoff=0, half_life_days=1,
                           restart=1, anchor_weight=0.4, penalties=(0, 0.5), k=3)
    raw, adjusted = result[0].row(0, named=True), result[0.5].row(0, named=True)
    assert raw["ids"] == adjusted["ids"] == [7, 6, -3]
    np.testing.assert_allclose(raw["scores"], [0.30, 0.12, 0.06], atol=1e-6)
    np.testing.assert_allclose(adjusted["scores"], raw["scores"] / np.sqrt([3.5, 2, 1.5]),
                               atol=1e-6)


def test_anchor_controls_walk_with_shared_history():
    events = pl.DataFrame({
        "catalog_cat": [8] * 7, "user_id": [1, 1, 2, 2, 3, 3, 4],
        "item_id": [1, 2, 1, 3, 2, 4, 5], "event_type": ["view"] * 7, ev.TIME: [-1] * 7,
    }).lazy()
    seeds = pl.DataFrame({"user_id": [1, 1], "catalog_cat": [8, 8], "anchor_item_id": [1, 2]})
    blocked = pl.DataFrame({"user_id": [1, 1, 1], "item_id": [1, 2, 100]})
    raw = ppr.recommend(events, seeds, blocked, cutoff=0)[0]
    assert raw["ids"].to_list() == [[3, 4], [4, 3]]
    isolated = pl.DataFrame({"user_id": [4], "catalog_cat": [8], "anchor_item_id": [5]})
    assert ppr.recommend(events, isolated, blocked, cutoff=0)[0]["ids"].to_list() == [[]]


def test_fixed_budget_and_union():
    seeds = pl.DataFrame({"user_id": [1], "catalog_cat": [2], "anchor_item_id": [0]})
    baseline = seeds.with_columns(ids=pl.lit(list(range(1, 501))))
    ranked = seeds.with_columns(ids=pl.lit([1, 501]))
    truth = pl.DataFrame({"user_id": [1, 1, 1], "catalog_cat": [2, 2, 2], "item_id": [0, 100, 501]})
    result = compare(seeds, ranked, baseline, truth)
    assert result["dcn_100"] == result["increment_100"] == result["fixed_budget_100"] == 0.5
    assert result["union_100"] == result["fixed_budget_500"] == 1
    assert result["union_size_100"] == 101
    with pytest.raises(ValueError, match="requests"):
        compare(seeds, ranked, baseline.head(0), truth)
