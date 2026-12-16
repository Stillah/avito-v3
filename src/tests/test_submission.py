import json

import polars as pl
import pytest

from src import evaluate as ev
from src import main
from src.ranking import blend
from src.ranking import submission as sub
from src.ranking.final_candidates import official_requests


@pytest.fixture
def data(tmp_path):
    catalog = pl.DataFrame(
        {"item_id": list(range(-2, 105)), "microcat_id": [3] * 106 + [4]}
    )
    catalog.cast(pl.Int32).write_parquet(tmp_path / "catalog.parquet")
    pl.DataFrame(
        {
            "request_id": ["r9_1", "r8_2"],
            "user_id": [9, 8],
            "anchor_item_id": [1, 2],
            "anchor_view_offset_us": [-1, -2],
        },
        schema_overrides={"user_id": pl.Int32, "anchor_item_id": pl.Int32},
    ).write_parquet(tmp_path / "requests.parquet")
    pl.DataFrame(
        {
            "user_id": [9],
            "item_id": [102],
            "event_type": ["first_text_message"],
            ev.TIME: [-25 * ev.DAY],
        },
        schema_overrides={"user_id": pl.Int32, "item_id": pl.Int32},
    ).write_parquet(tmp_path / "history.parquet")
    return tmp_path


def selection():
    return {
        "policy": sub.POLICY,
        "config": blend.policies()[sub.POLICY],
        "k": 100,
        "channels": blend.CHANNELS,
    }


def test_request_order_and_signed_csv(data):
    class Ranker:
        def predict(self, frame):
            return frame.collect()["als_score"].to_numpy()

    requests = official_requests(data)
    info = {
        "part": 0,
        "parts": 1,
        "files": ["features.parquet"],
        "selection": selection(),
    }
    (data / "official_part_0.json").write_text(json.dumps(info))
    features = (
        requests.reverse()
        .select(sub.QUERY)
        .join(
            pl.DataFrame({"item_id": [-2, -1, *range(3, 101)]}).cast(pl.Int32),
            how="cross",
        )
    )
    features = features.with_columns(
        als_pos=pl.lit(1),
        recent_pos=pl.lit(1),
        **{k: pl.lit(0.0) for k in sub.PPR_FEATURES},
    )
    features.with_columns(als_score=-pl.col("item_id")).write_parquet(
        data / "features.parquet"
    )
    rows = sub.predict(Ranker(), data, requests)
    sub.write_answer(rows, data, data)
    lines = (data / "answer.csv").read_text().splitlines()
    assert lines == [
        "request_id,item_ids",
        "r9_1,-2 -1 3 4 5 6 7 8 9 10",
        "r8_2,-2 -1 3 4 5 6 7 8 9 10",
    ]


@pytest.mark.parametrize("first", [1, 3, 102, 104, 999])
def test_reject_anchor_duplicate_old_contact_wrong_category_or_missing_item(
    data, first
):
    rows = official_requests(data).with_columns(
        ids=pl.lit([first, *range(3, 12)], dtype=pl.List(pl.Int32))
    )
    with pytest.raises(ValueError):
        sub.write_answer(rows, data, data)


def test_generate_and_score_extra_batch(tmp_path):
    class Ranker:
        def predict(self, frame):
            return frame.collect()["als_score"].to_numpy()

    data = tmp_path
    items = list(range(120))
    catalog = pl.DataFrame(
        {
            "item_id": items,
            "microcat_id": [1] * 120,
            "region_id": [1] * 120,
            "location_id": items,
        }
    )
    catalog.cast(pl.Int32).write_parquet(data / "catalog.parquet")
    events = [
        (uid, item, "view", -day * ev.DAY - item - 1)
        for uid in (1, 2)
        for day in range(7)
        for item in items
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
    ).write_parquet(data / "history.parquet")
    requests = pl.DataFrame(
        {
            "request_id": ["a", "b", "c"],
            "user_id": [1, 2, 2],
            "anchor_item_id": [1, 3, 4],
            "anchor_view_offset_us": [-2, -4, -5],
        },
        schema_overrides={"user_id": pl.Int32, "anchor_item_id": pl.Int32},
    )
    requests.head(1).write_parquet(data / "requests.parquet")
    requests.write_parquet(data / "requests_extra.parquet")
    cache = data / "cache"
    ev.prepare(data, cache)
    for source in ("collaborative", "ppr"):
        main.source_stage(data, cache, data, source, "cpu")
    main.rank_extra(Ranker(), data, cache, data, data)
    original = official_requests(data).with_columns(
        ids=pl.lit(list(range(4, 14)), dtype=pl.List(pl.Int32))
    )
    main.write_extra(data, data, data, original)
    assert pl.read_csv(data / "answer_extra.csv")["request_id"].to_list() == [
        "a",
        "b",
        "c",
    ]


def test_float32_near_ties_only(data):
    query = official_requests(data).select(sub.QUERY).head(1)
    scores = query.join(
        pl.DataFrame(
            {
                "item_id": range(13),
                "prediction": [
                    9.0,
                    8.0,
                    7.0,
                    6.0,
                    5.0,
                    4.0,
                    3.0,
                    2.0,
                    1.0,
                    0.1,
                    0.0999999,
                    -1.0,
                    -1.0000001,
                ],
            }
        ),
        how="cross",
    )
    reference = main.close_scores(scores)
    assert sorted(reference["item_id"]) == [9, 10]
    changed = scores.with_columns(prediction=pl.col("prediction") + 0.000001)
    actual = main.restore_precision(changed, reference).sort("item_id")
    assert actual["prediction"][9:11].equals(scores["prediction"][9:11])
    assert actual["prediction"][0] == changed["prediction"][0]
    with pytest.raises(ValueError, match="tolerance"):
        main.restore_precision(scores.with_columns(prediction=pl.lit(7.0)), reference)


def test_bad_checksum_preserves_submission(data):
    (data / "answer.csv").write_text("previous submission")
    rows = official_requests(data).with_columns(
        ids=pl.lit(list(range(3, 13)), dtype=pl.List(pl.Int32))
    )
    with pytest.raises(ValueError, match="checksum"):
        sub.write_answer(rows, data, data, expected_sha256="wrong")
    assert (data / "answer.csv").read_text() == "previous submission"


def test_extra_order_overlap_and_new_predictions(data):
    base = pl.read_parquet(data / "requests.parquet")
    more = base.head(1).with_columns(
        request_id=pl.lit("r9_3"), anchor_item_id=pl.lit(3)
    )
    pl.concat([base.tail(1), more, base.head(1)]).write_parquet(
        data / "requests_extra.parquet"
    )
    new = main.additional(data)
    assert new["request_id"].to_list() == ["r9_3"]
    old = official_requests(data).with_columns(
        ids=pl.lit(list(range(3, 13)), dtype=pl.List(pl.Int32))
    )
    extra = official_requests(data, "requests_extra.parquet")
    prediction = new.select(sub.QUERY).with_columns(
        ids=pl.lit(list(range(4, 14)), dtype=pl.List(pl.Int32))
    )
    rows = main.assemble(extra, old, [prediction])
    sub.write_answer(rows, data, data, extra=True)
    saved = pl.read_csv(data / "answer_extra.csv")
    assert saved["request_id"].to_list() == ["r8_2", "r9_3", "r9_1"]
    assert saved["item_ids"].to_list() == [
        "3 4 5 6 7 8 9 10 11 12",
        "4 5 6 7 8 9 10 11 12 13",
        "3 4 5 6 7 8 9 10 11 12",
    ]
    assert not (data / "answer.csv").exists()
    with pytest.raises(ValueError, match="Incomplete"):
        main.assemble(extra, old, [])
    more.write_parquet(data / "requests_extra.parquet")
    with pytest.raises(ValueError, match="unchanged"):
        main.additional(data)


def test_partitions_cover_every_batch_once():
    parts = [main.batch_range(539098 - 31038, i, 6) for i in range(6)]
    assert [j for a, b in parts for j in range(a, b)] == list(range(102))
    with pytest.raises(ValueError, match="partition"):
        main.batch_range(25000, 2, 2)


def test_all_labeled_days_including_former_test_folds(tmp_path):
    features = pl.DataFrame(
        {
            "query": [0] * 100,
            "user_id": [7] * 100,
            "catalog_cat": [2] * 100,
            "item_id": list(range(100)),
        }
    ).with_columns(**{name: pl.lit(0.0, dtype=pl.Float32) for name in sub.PPR_FEATURES})
    truth = features.head(1).select(*ev.GROUP, "item_id")
    for day in sub.DAYS:
        info = {
            "day": day,
            "history_days": min(7, day + 28),
            "selection": selection(),
            "first_test": -5,
            "seed": 42,
            "factors": 256,
            "requests": 1,
            "limit": 1,
            "pool_rows": 100,
        }
        (tmp_path / f"prepared_{day}.json").write_text(json.dumps(info))
        if day < -5:
            sub.training_examples(
                features, truth, day, columns=sub.PPR_FEATURES
            ).write_parquet(tmp_path / f"examples_{day}.parquet")
        else:
            features.write_parquet(tmp_path / f"features_{day}.parquet")
            truth.write_parquet(tmp_path / f"truth_{day}.parquet")
    training, folds = sub.training_set(tmp_path, tmp_path)
    rows = training.collect()
    assert [d["day"] for d in folds] == list(range(-27, 0))
    assert rows.height == 2700 and rows["qid"].n_unique() == 27
    assert rows["label"].sum() == 27
