import json

import polars as pl
import pytest

from src import evaluate as ev
from src.ranking import blend, submission as sub
from src.ranking.final_candidates import official_requests


@pytest.fixture
def data(tmp_path):
    catalog = pl.DataFrame({"item_id": list(range(-2, 105)), "microcat_id": [3] * 106 + [4]})
    catalog.cast(pl.Int32).write_parquet(tmp_path / "catalog.parquet")
    pl.DataFrame({"request_id": ["r9_1", "r8_2"], "user_id": [9, 8],
                  "anchor_item_id": [1, 2], "anchor_view_offset_us": [-1, -2]},
                 schema_overrides={"user_id": pl.Int32, "anchor_item_id": pl.Int32}
                 ).write_parquet(tmp_path / "requests.parquet")
    pl.DataFrame({"user_id": [9], "item_id": [102], "event_type": ["first_text_message"],
                  ev.TIME: [-25 * ev.DAY]}, schema_overrides={"user_id": pl.Int32, "item_id": pl.Int32}
                 ).write_parquet(tmp_path / "history.parquet")
    return tmp_path


def selection():
    return dict(policy=sub.POLICY, config=blend.policies()[sub.POLICY], k=100, channels=blend.CHANNELS)


def test_request_order_and_signed_csv(data):
    class Ranker:
        def predict(self, frame):
            return frame.collect()["als_score"].to_numpy()

    requests = official_requests(data)
    info = dict(part=0, parts=1, files=["features.parquet"], selection=selection())
    (data / "official_part_0.json").write_text(json.dumps(info))
    features = requests.reverse().select(sub.QUERY).join(
        pl.DataFrame({"item_id": [-2, -1, *range(3, 101)]}).cast(pl.Int32), how="cross")
    features = features.with_columns(als_pos=pl.lit(1), recent_pos=pl.lit(1),
                                     **{k: pl.lit(0.0) for k in sub.PPR_FEATURES})
    features.with_columns(als_score=-pl.col("item_id")).write_parquet(data / "features.parquet")
    rows = sub.predict(Ranker(), data, requests)
    sub.write_answer(rows, data, data)
    lines = (data / "answer.csv").read_text().splitlines()
    assert lines == ["request_id,item_ids", "r9_1,-2 -1 3 4 5 6 7 8 9 10", "r8_2,-2 -1 3 4 5 6 7 8 9 10"]


@pytest.mark.parametrize("first", [1, 3, 102, 104, 999])
def test_reject_anchor_duplicate_old_contact_wrong_category_or_missing_item(data, first):
    rows = official_requests(data).with_columns(
        ids=pl.lit([first, *range(3, 12)], dtype=pl.List(pl.Int32)))
    with pytest.raises(ValueError):
        sub.write_answer(rows, data, data)


def test_all_labeled_days_including_former_test_folds(tmp_path):
    features = pl.DataFrame({"query": [0] * 100, "user_id": [7] * 100, "catalog_cat": [2] * 100,
                             "item_id": list(range(100))}).with_columns(
        **{name: pl.lit(0.0, dtype=pl.Float32) for name in sub.PPR_FEATURES})
    truth = features.head(1).select(*ev.GROUP, "item_id")
    for day in sub.DAYS:
        info = dict(day=day, history_days=min(7, day + 28), selection=selection(), first_test=-5,
                    seed=42, factors=256, requests=1, limit=1, pool_rows=100)
        (tmp_path / f"prepared_{day}.json").write_text(json.dumps(info))
        if day < -5:
            sub.training_examples(features, truth, day, columns=sub.PPR_FEATURES).write_parquet(
                tmp_path / f"examples_{day}.parquet")
        else:
            features.write_parquet(tmp_path / f"features_{day}.parquet")
            truth.write_parquet(tmp_path / f"truth_{day}.parquet")
    training, folds = sub.training_set(tmp_path, tmp_path)
    rows = training.collect()
    assert [d["day"] for d in folds] == list(range(-27, 0))
    assert rows.height == 2700 and rows["qid"].n_unique() == 27
    assert rows["label"].sum() == 27
