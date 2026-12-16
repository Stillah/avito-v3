import numpy as np
import polars as pl
import pytest

from src import evaluate
from src.candgen.factorization import top_items
from src.metrics import means, request_metrics, rolling


def test_multiple_hits_and_distinct_truth():
    ndcg, recall = request_metrics([-5, 8, 7], [7, 7, 8, 9])
    discount = 1 / np.log2(3)
    assert ndcg == pytest.approx((discount + 0.5) / (1 + discount + 0.5))
    assert recall == pytest.approx(2 / 3)


def test_cutoffs_and_ideal_length():
    ranked = list(range(1, 102))
    ndcg, recall = request_metrics(ranked, {10, 11, 100, 101})
    assert ndcg == pytest.approx(
        (1 / np.log2(11)) / sum(1 / np.log2(i) for i in range(2, 6))
    )
    assert recall == 0.75
    assert request_metrics(ranked, ranked) == (1, 100 / 101)


def test_empty_predictions_and_labels():
    assert request_metrics([], [1]) == (0, 0)
    assert request_metrics([1], []) == (0.0, None)


def test_duplicate_predictions():
    with pytest.raises(ValueError):
        request_metrics([2, 2], {2})


def test_equal_day_weights_and_rolling_window():
    rows = [
        {"scored": n, "ndcg_at_10": v, "recall_at_100": v}
        for n, v in [(100, 1), (1, 0)] + [(0, None)] * 6
    ]
    rolling(rows)
    assert means(rows)["ndcg_at_10"] == 0.5
    assert rows[6]["rolling_recall_at_100"] == 0.5
    assert rows[7]["rolling_recall_at_100"] == 0
    assert means(rows[2:])["ndcg_at_10"] is None


def test_same_buyer_different_anchors():
    seeds = pl.DataFrame(
        {"user_id": [1, 1], "catalog_cat": [2, 2], "anchor_item_id": [0, 101]}
    )
    ranked = pl.DataFrame(
        {"user_id": [1], "catalog_cat": [2], "ids": [list(range(101))]}
    )
    truth = pl.DataFrame(
        {"user_id": [1, 1], "catalog_cat": [2, 2], "item_id": [0, 100]}
    )
    # Removing 0 promotes 100 into the first list. Only 0 hits in the second.
    result = evaluate.score(seeds, ranked, truth)
    assert result["positives"] == 3
    assert result["scored"] == 2
    assert result["recall_at_100"] == 0.75
    assert result["ndcg_at_10"] == pytest.approx(0.5 / (1 + 1 / np.log2(3)))


def test_partial_top_k_matches_full_sort():
    ids = np.arange(-350, 350, dtype=np.int32)
    scores = np.random.default_rng(14).integers(-8, 8, size=len(ids)).astype(float)
    scores[::6] = -np.inf
    order = np.lexsort((ids, -scores))
    np.testing.assert_array_equal(top_items(scores, ids), ids[order[:101]])


def test_ties_and_masked_items():
    scores = np.array([1.0, -np.inf, 2.0, 1.0])
    ids = np.array([-2147483648, -2, 3, 4])
    np.testing.assert_array_equal(top_items(scores, ids, 2), [3, -2147483648])
    np.testing.assert_array_equal(top_items(scores, ids), [3, -2147483648, 4])


def test_reuse_cache(cache):
    assert evaluate.prepare(cache.parent, cache) == -9


def test_cutoff_and_eligibility(cache):
    past = evaluate.views(cache, -2)
    seeds = evaluate.requests(past, -evaluate.DAY, 0)
    assert seeds["anchor_item_id"].to_list() == [-1, 2]
    assert seeds["anchor_view_offset_us"][0] == -evaluate.DAY - 1
    result = evaluate.run_day(cache, -1, 0, evaluate.recent)
    assert (result["scored"], result["no_positives"], result["positives"]) == (1, 1, 2)
    assert result["ndcg_at_10"] == pytest.approx(0.5 / (1 + np.log2(3)))
    assert result["ndcg_at_10_nonempty"] == pytest.approx(1 / (1 + np.log2(3)))
    assert result["recall_at_100"] == 0.5


def test_full_week_preserves_requests_and_labels(cache):
    def check_week(past, groups, contacts):
        events = past.collect()
        assert events[evaluate.TIME].min() == -8 * evaluate.DAY
        assert events[evaluate.TIME].max() == -evaluate.DAY - 1
        assert set(events["item_id"]) == {-1, 2, 3, 4, 5, 6}
        assert contacts.rows() == [(-2, 3)]  # even older than the week
        ranked = evaluate.recent(past, groups, contacts)
        ids = ranked.filter(pl.col("user_id") == -2)["ids"][0].to_list()
        assert sorted(ids) == [-1, 2, 4, 6]
        return ranked

    week = evaluate.run_day(cache, -1, 0, check_week, history_days=7)
    one = evaluate.run_day(cache, -1, 0, evaluate.recent, history_days=1)
    for key in ("requests", "scored", "no_positives", "positives"):
        assert week[key] == one[key]
    assert week["recall_at_100"] == 1.0
    assert one["recall_at_100"] == 0.5


def test_invalid_history_window(cache):
    with pytest.raises(ValueError):
        evaluate.run_day(cache, -1, 0, evaluate.recent, history_days=0)


def test_week_moves_with_the_target_day(cache):
    windows = []

    def record_window(past, groups, contacts):
        windows.append(
            set(
                past.select(pl.col(evaluate.TIME) // evaluate.DAY).collect().to_series()
            )
        )
        return evaluate.recent(past, groups, contacts)

    for day in (-2, -1):
        evaluate.run_day(cache, day, 0, record_window, history_days=7)
    assert windows == [set(range(-9, -2)), set(range(-8, -1))]


@pytest.mark.parametrize(
    "ids",
    [[2, 2], [3], [5], [7]],
    ids=["duplicate", "contacted", "category", "unknown"],
)
def test_reject_invalid_rankings(cache, ids):
    past = evaluate.views(cache, -2)
    contacts = pl.DataFrame(
        {"user_id": [-2], "item_id": [3]},
        schema={"user_id": pl.Int32, "item_id": pl.Int32},
    )
    with pytest.raises(ValueError):
        evaluate.validate(
            pl.DataFrame(
                {"user_id": [-2], "catalog_cat": [8], "ids": [ids]},
                schema={
                    "user_id": pl.Int32,
                    "catalog_cat": pl.Int32,
                    "ids": pl.List(pl.Int32),
                },
            ),
            past,
            contacts,
        )


def test_k500_and_recent_union():
    from src.metrics import retrieval_metrics

    ranking = list(range(1, 502))
    values = retrieval_metrics(ranking, {1, 101, 500, 501}, [501, 1])
    assert values["recall_at_100"] == 0.25
    assert values["recall_at_500"] == 0.75
    assert values["seen_recall_at_500"] == 0.5
    assert values["unseen_recall_at_100"] == 0
    assert values["unseen_recall_at_500"] == 1
    assert values["incremental_recall_at_100"] == 0
    assert values["incremental_recall_at_500"] == 0.5
    assert values["union_recall_at_500"] == 1


def test_seen_includes_older_views_beyond_recent_cutoff():
    from src.metrics import retrieval_metrics

    values = retrieval_metrics([100], {100}, list(range(101)))
    assert values["seen_recall_at_100"] == 1
    assert values["unseen_recall_at_100"] is None
    assert values["incremental_recall_at_100"] == 1
    rows = [values, retrieval_metrics([], {100}, [])]
    assert means(rows)["seen_recall_at_100"] == 1
    assert means(rows)["unseen_recall_at_100"] == 0


def test_external_predictions_match_csv(cache, tmp_path):
    predictions = pl.DataFrame(
        {"user_id": [-2], "anchor_item_id": [-1], "item_ids": [[-1, 6, 2]]}
    )
    csv_path = tmp_path / "predictions.csv"
    csv_path.write_text(
        "day,request_id,item_ids\n-1,r_-2_-1,-1 6 2\n-1,r_12_2,\n-2,r_1_2,8\n"
    )
    args = {"cache": cache, "day": -1, "history_days": 1, "limit": 0}
    result = evaluate.benchmark(predictions, **args)
    assert result == evaluate.benchmark(csv_path, **args)
    grouped = pl.DataFrame({"user_id": [-2], "catalog_cat": [8], "ids": [[-1, 6, 2]]})
    assert result == evaluate.benchmark(grouped, **args)
    assert result["ndcg_at_10"] == 0.5
    assert result["ndcg_at_10_nonempty"] == 1
    assert result["recall_at_100"] == 1
    assert result["recent_recall_at_100"] == 0.5
    assert result["incremental_recall_at_100"] == 0.5
    assert result["seen_scored"] == result["unseen_scored"] == 1


def test_missing_predictions_are_zero(cache):
    predictions = pl.DataFrame({"request_id": ["r_12_2"], "item_ids": [[]]})
    result = evaluate.benchmark(predictions, cache=cache, day=-1)
    assert result["scored"] == 1
    assert result["seen_recall_at_100"] == 0
    assert result["unseen_recall_at_100"] is None
    assert result["recall_at_500"] == 0


def test_per_anchor_lists_are_not_shared():
    seeds = pl.DataFrame(
        {"user_id": [1, 1], "catalog_cat": [2, 2], "anchor_item_id": [1, 2]}
    )
    frame = seeds.select("user_id", "anchor_item_id").with_columns(
        ids=pl.Series([[2], [3]])
    )
    truth = pl.DataFrame({"user_id": [1], "catalog_cat": [2], "item_id": [3]})
    result = evaluate.score(seeds, evaluate.prediction_frame(frame, seeds, -1), truth)
    assert result["ndcg_at_10"] == 0.5


@pytest.mark.parametrize("ids", [[2, 2], [3], [5], [7], [1.2], [2, None]])
def test_reject_invalid_external(cache, ids):
    frame = pl.DataFrame({"request_id": ["r_-2_-1"], "item_ids": [ids]})
    with pytest.raises(ValueError):
        evaluate.benchmark(frame, cache=cache, day=-1)


def test_reject_duplicate_and_unknown_requests(cache):
    frame = pl.DataFrame({"request_id": ["r_-2_-1"], "item_ids": [[2]]})
    with pytest.raises(ValueError, match="Repeated"):
        evaluate.benchmark(pl.concat([frame, frame]), cache=cache, day=-1)
    with pytest.raises(ValueError, match="Unknown"):
        evaluate.benchmark(
            frame.with_columns(request_id=pl.lit("other")), cache=cache, day=-1
        )


def test_als_weights_and_cutoff():
    from src.candgen.als import weighted_events

    events = pl.DataFrame(
        {
            "user_id": [-2] * 4,
            "catalog_cat": [8] * 4,
            "item_id": [1] * 4,
            "event_type": ["view", "favorite", "first_text_message", "view"],
            evaluate.TIME: [-4 * evaluate.DAY, -2 * evaluate.DAY, -evaluate.DAY, 0],
        }
    )
    weights = weighted_events(events.lazy(), 0, 2).collect()["weight"]
    assert weights.to_list() == pytest.approx([0.25, 2.5, 10 / np.sqrt(2)])


def test_als_ranking_and_timings(cache, tmp_path):
    params = {"epochs": 2, "factors": 4}
    result = evaluate.run_day(
        cache,
        -1,
        0,
        None,
        history_days=7,
        model="als",
        params=params,
        candidate_dir=tmp_path / "candidates",
    )
    candidates = pl.read_parquet(tmp_path / "candidates" / "als_-1.parquet")
    assert candidates["scores"].list.len().equals(candidates["ids"].list.len())
    assert result["recall_at_100"] == result["recall_at_500"] == 1
    assert result["incremental_recall_at_500"] == 0
    assert result["training_seconds"] >= 0
    assert result["inference_seconds"] >= 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ials_seed_and_scores(cache, device):
    import torch

    from src.candgen.als import recommend

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    _, events, _, groups, contacts = evaluate.fold_inputs(cache, -1, 0, 7)

    def fit(seed):
        return recommend(
            events,
            groups,
            contacts,
            cutoff=-evaluate.DAY,
            factors=64,
            device=device,
            seed=seed,
            epochs=2,
            return_scores=True,
        ).sort(evaluate.GROUP)

    first, repeat = fit(42), fit(42)
    assert first["ids"].to_list() == repeat["ids"].to_list()
    scores = first["scores"].explode().to_numpy()
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores, repeat["scores"].explode().to_numpy(), atol=1e-5)
    assert not np.array_equal(scores, fit(43)["scores"].explode().to_numpy())


def test_ials_does_not_fall_back_to_cpu(monkeypatch):
    import torch

    from src.candgen.als import recommend

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        recommend(None, None, None, cutoff=0, device="cuda")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ials_cg_matches_dense_normal_equations(device):
    import torch

    from src.candgen.als import _cg_update

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    obs = np.array([[11.0, 0.0, 2.0, 4.0], [0.0, 3.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    y = np.array([[1.0, 2.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    reg = 0.2
    expected = []
    for row in obs:
        gram = y.T @ np.diag(np.where(row > 0, row, 1.0)) @ y + reg * np.eye(3)
        expected.append(np.linalg.solve(gram, y.T @ row))
    x = torch.full((3, 3), 0.01, dtype=torch.float64, device=device)
    _cg_update(
        torch.tensor(obs, device=device).to_sparse_csr(),
        x,
        torch.tensor(y, device=device),
        reg,
    )
    np.testing.assert_allclose(x.cpu().numpy(), expected, atol=1e-9)


def test_empty_targets_after_removing_anchor_and_all_empty_days():
    seeds = pl.DataFrame(
        {"user_id": [1, 1], "catalog_cat": [2, 2], "anchor_item_id": [8, 9]}
    )
    predictions = seeds.with_columns(ids=pl.Series([[8], [8]]))
    truth = pl.DataFrame({"user_id": [1], "catalog_cat": [2], "item_id": [8]})
    mixed = evaluate.score(seeds, predictions, truth)
    assert mixed["ndcg_at_10"] == 0.5
    assert mixed["ndcg_at_10_nonempty"] == mixed["recall_at_100"] == 1
    empty = evaluate.score(seeds, predictions, truth.head(0))
    assert empty["ndcg_at_10"] == 0 and empty["ndcg_at_10_nonempty"] is None
    assert empty["recall_at_100"] is None and empty["no_positives"] == 2
    rolling([mixed, empty])
    assert empty["rolling_ndcg_at_10"] == 0.25
    assert empty["rolling_ndcg_at_10_nonempty"] == 1
