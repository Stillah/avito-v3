import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from src import evaluate as ev
from src.candgen.item2vec import sentences
from src.candgen.pinner_data import FrozenVectors, sample_actions
from src.candgen.pinnerformer import PinnerFormer, dense_loss
from src.scripts.pinnerformer import compare_hybrid, experiment


def test_pretraining_collapses_only_consecutive_repeats():
    rows = pl.DataFrame({"user_id": [1] * 6, "catalog_cat": [2] * 5 + [3],
                         "item_id": [3, 3, -1, 3, -2, 3], ev.TIME: list(range(6))})
    assert sentences(rows.lazy()).to_series().to_list() == ["3 -1 3 -2"]


@pytest.mark.parametrize("daily_windows", [False, True])
def test_dense_prefix_sampling(daily_windows):
    # One valid future view at +24h, another just outside the horizon, one
    # previously contacted listing, tied time, non-view, and a separate buyer.
    t = -400000
    frame = pl.DataFrame({
        "user_id": [1] * 8 + [2] * 2, "catalog_cat": [1] * 10,
        "kind": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        "idx": [0, 1, 2, 3, 0, 4, 5, 6, 7, 8],
        "ts": [t, t, t + 2, t + 3, t + 4, t + 86400, t + 86401, -100, -90, -10],
        "contact": [0, 0, 0, t - 1, 0, 0, 0, 0, 0, 0],
    }).cast(pl.Int32)
    got = set()
    for seed in range(5):
        s = sample_actions(frame, 0, 16, 16, np.random.default_rng(seed), daily_windows=daily_windows)
        assert len(s.starts) >= 1
        for start, positions, targets in zip(s.starts, s.positions, s.targets, strict=True):
            for pos, target in zip(positions, targets):
                if target != -1:
                    assert target not in [2, 3, 7, 8]
                    if start + pos == 0:
                        got.add(int(target))
    assert got == {4}


def test_daily_windows_cover_early_actions_and_cross_midnight():
    day = 86400
    times = [-28 * day + i for i in range(9)] + [-27 * day + 3, -9 * day,
                                                  -7 * day - 1, -7 * day, -6 * day, -6 * day + 1]
    n = len(times)
    frame = pl.DataFrame({"user_id": [1] * n, "catalog_cat": [2] * n, "idx": range(n),
                          "kind": [0] * n, "contact": [0] * n, "ts": times}).cast(pl.Int32)
    samples = sample_actions(frame, -5 * day, 4, 8, np.random.default_rng(42), daily_windows=True)
    pairs = {}
    for start, length, pos, labels in zip(samples.starts, samples.lengths, samples.positions,
                                          samples.targets, strict=True):
        assert 1 <= length <= 4
        for p, target in zip(pos, labels):
            if target == -1:
                continue
            i = start + p
            assert 0 <= p < length and i not in pairs
            assert times[i] < times[target] <= times[i] + day < -5 * day
            assert times[start] // day >= times[i] // day - 6
            pairs[i] = target
    assert set(pairs) == {*range(9), 11, 12}
    assert pairs[8] == 9 and pairs[11] == 12 and pairs[12] == 13


def test_causal_queries_and_gradients():
    torch.manual_seed(42)
    bank = SimpleNamespace(vectors=torch.randn(9, 8), codes=torch.ones(9, 3, dtype=torch.long),
                           known=torch.ones(9, dtype=torch.bool))
    model = PinnerFormer([2] * 3, 8, dim=16, layers=1, output_dim=8, max_len=4).eval()
    history = torch.tensor([[[0, 0, -40], [1, 1, -30], [2, 0, -20], [3, 1, -5]],
                            [[4, 0, -80], [5, 0, -66], [6, 0, -22], [7, 1, -10]]])
    pos = torch.tensor([[0, 1], [0, 1]])
    changed = history.clone()
    changed[:, 2:] = torch.tensor([8, 2, -1])
    query = model(bank, history, pos)
    torch.testing.assert_close(query, model(bank, changed, pos))
    torch.testing.assert_close(query.norm(dim=-1), torch.ones(2, 2))
    targets = torch.tensor([[2, 3], [6, -1]])
    loss = dense_loss(model, bank, history, pos, targets, torch.tensor([2, 7, 8]), torch.zeros(9))
    assert loss.item() > 0
    loss.backward()
    for layer in (model.blocks[0].qkv, model.item_head[0], model.query_head[-1]):
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum() > 0


def test_hybrid_increments_count_unique_eligible_hits():
    seeds = pl.DataFrame({"user_id": [1], "catalog_cat": [2], "anchor_item_id": [-3]})
    base = seeds.with_columns(ids=pl.lit([1, 2]))
    pf = seeds.select(ev.GROUP).with_columns(ids=pl.lit([-3, 2, 4]))
    truth = pl.DataFrame({"user_id": [1] * 3, "catalog_cat": [2] * 3, "item_id": [-3, 2, 4]})
    result = compare_hybrid(seeds, pf, base, truth, SimpleNamespace(ids=np.array([-3, 2])))
    assert result["positive_coverage"] == 0.5
    assert result["pf_warm"] == 1
    assert result["pf_cold"] == 1
    assert result["increment_100"] == 0.5
    assert result["union_size_500"] == 3
    assert result["combined_100"] == 1


def test_pretraining_cutoff(tmp_path):
    (tmp_path / "item2vec.json").write_text(json.dumps({"end_day_exclusive": -11}))
    with pytest.raises(ValueError, match="overlaps"):
        FrozenVectors(tmp_path, -12)


@pytest.mark.parametrize("start,end", [(-28, -4), (-28, -6), (-27, -5)])
def test_shared_dates_must_match(tmp_path, start, end):
    meta = dict(start_day=start, end_day_exclusive=end)
    (tmp_path / "item2vec.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="match"):
        FrozenVectors(tmp_path, -28, shared_end=-5)


@pytest.mark.parametrize("shared_start", [None, -9])
def test_pipeline(tmp_path, shared_start):
    cache = tmp_path / "cache"
    items = np.arange(-6, 6)
    catalog = pl.DataFrame({"item_id": items, "location_id": items % 4,
                            "region_id": items % 2, "microcat_id": items % 2 - 2})
    catalog.cast(pl.Int32).write_parquet(tmp_path / "catalog.parquet")
    rows = [(buyer, i, "view", d * ev.DAY - (7 - i) * 1_000_000)
            for d in range(-8, 1) for buyer in (-1, 0, 2) for i in items]
    rows += [(-1, -3, "first_text_message", -7 * ev.DAY - 9),
             (-1, 2, "favorite", -6 * ev.DAY - 9)]
    pl.DataFrame(rows, orient="row", schema={"user_id": pl.Int32, "item_id": pl.Int32,
                 "event_type": pl.String, ev.TIME: pl.Int64}).write_parquet(tmp_path / "history.parquet")
    ev.prepare(tmp_path, cache)
    np.save(tmp_path / "items.npy", items[:8].astype(np.int32))
    np.save(tmp_path / "vectors.npy", np.eye(8, dtype=np.float16))
    meta = dict(start_day=-9, end_day_exclusive=-1 if shared_start else -8, dim=8)
    (tmp_path / "item2vec.json").write_text(json.dumps(meta))
    args = SimpleNamespace(data=tmp_path, vectors=tmp_path, output=tmp_path / "output",
                           cache=cache, seed=1, device="cuda" if torch.cuda.is_available() else "cpu",
                           max_len=16, layers=1, dim=16, start_day=-1, end_day=-1,
                           shared_start_day=shared_start,
                           limit=0, hybrid=None, batch_size=4, positions=4, negatives=12, epochs=1, lr=0.001)
    experiment(args)
    report = json.loads((args.output / "summary.json").read_text())
    assert report["daily_mean"]["recall_at_100"] == 1
    assert report["parameters"]["training_log"][0]["supervised_positions"] > 0
    assert report["parameters"]["training_start_day"] == (shared_start or -8)
    assert report["parameters"]["training_end_day_exclusive"] == -1
    windows = report["parameters"]["training_log"][0]["windows"]
    assert windows > 6 if shared_start else windows == 6
    ranked = pl.read_parquet(args.output / "pinner_-1.parquet")
    assert ranked.height == 6
    for uid, cat, ids, scores in ranked.iter_rows():
        assert all(i % 2 - 2 == cat for i in ids)
        assert scores == sorted(scores, reverse=True)
        assert uid != -1 or -3 not in ids
