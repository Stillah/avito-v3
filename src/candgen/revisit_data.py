"""Prepare ragged listing histories for a repeat-visit retrieval model."""

import argparse
import json
from pathlib import Path

import polars as pl

from src import evaluate as ev
from src.candgen.intent import _age, _log, HOUR
from src.ranking.features import QUERY

c = pl.col
GROUP = ev.GROUP
PAIR = ev.PAIR
TIME = ev.TIME
MAX_LEN = 96


def behavior(events, groups, cutoff):
    # Compute elapsed times across the buyer's full observed browsing stream, before
    # filtering to the chosen category. The last action has no observed duration.
    events = (events.filter(c(TIME) < cutoff)
              .join(groups.select("user_id").unique().lazy(), on="user_id", how="semi")
              .select(*GROUP, "item_id", TIME, "event_type").collect(engine="streaming")
              .sort("user_id", TIME, "item_id", "event_type"))
    t = c(TIME)
    gap = t.diff().over("user_id")
    events = (events.with_columns(before=gap).with_columns(
        session=(c("before").is_null() | (c("before") >= HOUR // 2)).cast(pl.UInt32).cum_sum(),
        after=t.shift(-1).over("user_id") - t,
        next_kind=c("event_type").shift(-1).over("user_id"),
        next_item=c("item_id").shift(-1).over("user_id"),
        pos=pl.int_range(0, pl.len()).over("user_id"),
        end_pos=pl.len().over("user_id"),
    ).join(groups, on=GROUP, how="semi", maintain_order="left"))
    events = events.with_columns(
        previous=t.diff().over(PAIR),
        lifetime_pos=pl.int_range(0, pl.len()).over(GROUP),
    )
    view = c("event_type") == "view"
    save = c("event_type") == "favorite"
    amount = ((c("after") / 1_000_000).clip(0, 300))
    age = cutoff - t
    profile = events.group_by(GROUP).agg(
        total=pl.len(), last=t.max(), first=t.min(), last_session=c("session").last(),
        user_visits=_log(c("session").n_unique()), user_items=_log(c("item_id").n_unique()),
        user_saves=_log(save.sum()), user_messages=_log((c("event_type") == "first_text_message").sum()),
        user_duration=_log(amount.filter(view).median()),
        user_recent=_log((age <= HOUR).sum()), user_today=_log((age <= ev.DAY).sum()),
        user_active=_log((t // ev.DAY).n_unique()),
    )
    observed = (events.filter(view | save).group_by(*GROUP, "item_id").agg(
        seen=t.max(), started=t.min(), n=pl.len(), saved=save.sum(),
        sessions=c("session").n_unique(), recently=c("session").last(),
        event_idx=c("lifetime_pos").last(), first_idx=c("lifetime_pos").first(),
        subsequent=(c("end_pos").cast(pl.Int64) - c("pos") - 1).last(),
        duration=amount.filter(view).last(), longest=amount.filter(view).max(),
        duration_avg=amount.filter(view).mean(), duration_total=amount.filter(view).sum(),
        next_same=(c("next_item") == c("item_id")).last(),
        next_save=(c("next_kind") == "favorite").last(),
        next_message=(c("next_kind") == "first_text_message").last(),
        last_before=c("before").last(), last_after=c("after").last(),
        before_first=c("before").first(), after_first=c("after").first(),
        previous_visit=c("previous").last(), max_gap=c("previous").max(),
        last_saved=t.filter(save).max(), last_view=t.filter(view).max(),
        quick=(age <= 15*60_000_000).sum(), recent=(age <= HOUR).sum(),
        today=(age <= ev.DAY).sum(), days=(t // ev.DAY).n_unique(),
        decay_sum=pl.lit(2.).pow(-age / (6 * HOUR)).sum(),
        long_views=(view & (c("after") >= 30_000_000)).sum(),
    ))
    return observed.join(profile, on=GROUP)


def features(events, groups, contacts, catalog, window, cutoff):
    candidates = (behavior(events, groups, cutoff)
                  .join(contacts, on=PAIR, how="anti")
                  .sort(["seen", "item_id"], descending=[True, False])
                  .with_columns(rank=c("item_id").cum_count().over(GROUP))
                  .filter(c("rank") <= MAX_LEN))
    ids = candidates.select("item_id").unique().lazy()
    geo = (pl.scan_parquet(catalog).select("item_id", "location_id", "region_id")
           .join(ids, on="item_id", how="semi").collect(engine="streaming"))
    activity = (window.filter(c(TIME) < cutoff)
                .join(ids, on="item_id", how="semi").group_by("item_id")
                .agg(pop=pl.len(), users=c("user_id").n_unique(),
                     saves=(c("event_type") == "favorite").sum(),
                     contacts=(c("event_type") == "first_text_message").sum(),
                     pop6=(c(TIME) >= cutoff - 6 * HOUR).sum(),
                     first_event=c(TIME).min(), last_event=c(TIME).max())
                .collect(engine="streaming"))
    frame = candidates.join(geo, on="item_id").join(activity, on="item_id", how="left")
    since = c("total").cast(pl.Int64) - c("event_idx") - 1
    feature_rows = frame.select(
        *GROUP, "item_id", "rank", c("^user_.*$").exclude("user_id"),
        age=_age(cutoff - c("seen")), first_age=_age(cutoff - c("started")),
        latest_view=_age(cutoff - c("last_view")), latest_save=_age(cutoff - c("last_saved")),
        span=_age(c("seen") - c("started")), prior_gap=_age(c("previous_visit")),
        largest_gap=_age(c("max_gap")), first_prev=_age(c("before_first")),
        first_next=_age(c("after_first")), prev=_age(c("last_before")), following=_age(c("last_after")),
        last_action=c("last_after").is_null(), seen=c("last_view").is_not_null(),
        **{name: c(name) for name in ("next_same", "next_message", "next_save")},
        saved=c("saved") > 0, frequency=_log(c("n")), active_days=_log(c("days")),
        recent15=_log(c("quick")), recent60=_log(c("recent")), today=_log(c("today")),
        demand=_log(c("decay_sum")), frequency_share=c("n") / c("total"),
        session_count=_log(c("sessions")), continued=c("sessions") > 1, last_session=c("recently") == c("last_session"),
        events_back=_log(since), events_user=_log(c("subsequent")),
        visits_before=_log(c("first_idx")), items_back=_log(c("rank") - 1),
        lag=_age(c("last") - c("seen")), user_gap=_age(cutoff - c("last")),
        user_span=_age(c("last") - c("first")), user_size=_log(c("total")),
        dwell=_log(c("duration")), dwell_mean=_log(c("duration_avg")), dwell_max=_log(c("longest")),
        dwell_total=_log(c("duration_total")), long_views=_log(c("long_views")),
        location_freq=pl.len().over(*GROUP, "location_id") / pl.len().over(GROUP),
        region_freq=pl.len().over(*GROUP, "region_id") / pl.len().over(GROUP),
        popularity=_log(c("pop")), buyers=_log(c("users")), saves=_log(c("saves")),
        contacts=_log(c("contacts")), trend=c("pop6") / (c("pop") + 3),
        freshness=_age(cutoff - c("last_event")), listing_age=_age(cutoff - c("first_event")),
        save_share=c("saves") / (c("pop") + 5), message_share=c("contacts") / (c("pop") + 5),
    )
    keys = [*GROUP, "item_id", "rank"]
    columns = [k for k in feature_rows.columns if k not in keys]
    return feature_rows.with_columns(c(columns).cast(pl.Float32).fill_null(0.0)), columns


def prepare(cache, data, output, day, train):
    if day < -21 or day >= 0 or (train and day >= -5):
        raise ValueError("Need seven pre-cutoff days and training before day -5")
    seeds, window, past, groups, contacts = ev.fold_inputs(cache, day, 0 if train else 5000, 7)
    truth = ev.eligible_views(ev.views(cache, day), groups, contacts)
    if train:
        # Lists with no positives cannot affect expected gain at any position.
        groups = groups.join(truth, on=GROUP, how="semi")
    feature_rows, columns = features(window, groups, contacts, data / "catalog.parquet", window, day * ev.DAY)
    output.mkdir(parents=True, exist_ok=True)
    if train:
        profile = (truth.group_by(GROUP).len(name="targets")
                   .join(seeds.group_by(GROUP).len(name="anchors"), on=GROUP))
        feature_rows = (feature_rows.join(profile, on=GROUP)
                        .join(truth.select(PAIR).with_columns(hit=pl.lit(1)), on=PAIR, how="left")
                        .with_columns(pl.col("hit").fill_null(0)))
    else:
        history = ev.history_lists(ev.eligible_views(past, groups, contacts))
        for name, frame in (("seeds", seeds.select(QUERY)), ("history", history),
                            ("truth", truth), ("blocked", contacts)):
            frame.write_parquet(output / f"repeat_{name}_{day}.parquet")
    feature_rows = feature_rows.sort(*GROUP, "rank")
    feature_rows.write_parquet(output / f"repeat_{day}.parquet")
    info = dict(day=day, train=train, columns=columns, rows=feature_rows.height, requests=seeds.height,
                groups=feature_rows.select(GROUP).n_unique())
    (output / f"repeat_{day}.json").write_text(json.dumps(info))
    print(day, info["requests"], info["groups"], info["rows"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("repeat"))
    parser.add_argument("--days", type=int, nargs="+", required=True)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    for day in args.days:
        prepare(args.cache, args.data, args.output, day, args.train)
