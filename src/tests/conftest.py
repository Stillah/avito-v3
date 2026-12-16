import polars as pl
import pytest

from src import evaluate


@pytest.fixture
def cache(tmp_path):
    root = tmp_path
    cache = root / "cache"
    t = -evaluate.DAY
    start = t - evaluate.DAY // 4
    pl.DataFrame(
        {"item_id": [-1, 2, 3, 4, 5, 6, 8, 9], "microcat_id": [8, 8, 8, 8, 9, 8, 8, 8]},
        schema_overrides={"item_id": pl.Int32, "microcat_id": pl.Int32},
    ).write_parquet(root / "catalog.parquet")
    events = [
        (-2, 3, "first_text_message", t - 7 * evaluate.DAY - 2),
        (-2, 8, "view", t - 7 * evaluate.DAY - 1),  # just outside the week
        (-2, 6, "view", t - 7 * evaluate.DAY),  # oldest allowed view
        *((-2, 2, "view", t - d * evaluate.DAY) for d in range(2, 7)),
        (-2, 2, "view", start - 4),
        (-2, 3, "view", start - 3),
        (-2, 4, "view", start - 2),
        (-2, 5, "view", start - 1),
        (-2, -1, "view", start),
        (-2, -1, "view", t - 1),
        (-2, 7, "view", t - 1),  # outside snapshot
        (12, 2, "view", start),  # no eligible next-day views
        (-2, 4, "first_text_message", t),  # after prediction
        (55, 9, "view", t),  # outside training
        (-2, 2, "view", t),
        (-2, 2, "view", t + 1),
        (-2, -1, "view", t + 2),
        (-2, 3, "view", t + 3),
        (-2, 5, "view", t + 4),
        (-2, 7, "view", t + 5),
        (-2, 4, "favorite", t + 6),
        (-2, 6, "view", -1),  # unseen in one-day training, still relevant
    ]
    pl.DataFrame(
        events,
        orient="row",
        schema={
            "user_id": pl.Int32,
            "item_id": pl.Int32,
            "event_type": pl.String,
            evaluate.TIME: pl.Int64,
        },
    ).write_parquet(root / "history.parquet")
    assert evaluate.prepare(root, cache) == -9
    return cache
