"""Buyer-specific daily return patterns computed from strictly earlier events."""

import argparse
from pathlib import Path

import polars as pl

from src import evaluate as ev
from src.candgen.intent import _age, _log, HOUR

c = pl.col
GROUP, PAIR, TIME = ev.GROUP, ev.PAIR, ev.TIME


def profiles(raw, groups, cutoff):
    # Keep the full stream (including off-catalog actions) for dwell times only.
    # Features that describe the current market use catalog categories.
    t = c(TIME)
    buyer = "user_id"
    view = c("event_type") == "view"
    save = c("event_type") == "favorite"
    gap = (t.shift(-1).over(buyer) - t) / 1_000_000
    events = (raw.filter(t < cutoff)
              .join(groups.select(buyer).unique(), on=buyer, how="semi")
              .sort(buyer, TIME, "item_id", "event_type")
              .with_columns(day=t // ev.DAY, delta=gap,
                            prev_category=c("catalog_cat").shift(1).over(buyer),
                            next_item=c("item_id").shift(-1).over(buyer)))
    day = c("day")
    age = cutoff - t
    global_stats = (events.group_by(buyer)
                    .agg(buyer_depth=_log(pl.len()), buyer_session_gap=_age(age.min()),
                         buyer_dwell=_log(c("delta").clip(0, 300).filter(view).median()),
                         buyer_omitted=c("catalog_cat").is_null().mean(),
                         buyer_multi=_log(c("catalog_cat").n_unique())))
    events = (events.join(groups, on=GROUP, how="semi", maintain_order="left")
              .with_columns(first_day=day.min().over(PAIR),
                            first_save=pl.when(save).then(day).min().over(PAIR),
                            next_day=day.shift(-1).over(PAIR)))
    # Use one record per listing and day. The last historical day has no known
    # next-day outcome and never enters the transition-rate denominators.
    visits = (events.group_by(*GROUP, "item_id", "day")
              .agg(first_day=c("first_day").first(), first_save=c("first_save").first(),
                   n_views=view.sum(), saved=save.any(), next_day=c("next_day").last(),
                   last=t.max())
              .sort(*GROUP, "day", "last", "item_id"))
    past_day = day < cutoff // ev.DAY - 1
    is_saved = (c("first_save") <= day).fill_null(False)
    returned = (c("next_day") == day + 1).fill_null(False)
    repeated = c("first_day") < day
    def rate(mask):
        eligible = past_day & mask
        return ((eligible & returned).sum() + 0.5) / (eligible.sum() + 5)

    daily = (visits.group_by(GROUP)
             .agg(
                 revisit_propensity=rate(pl.lit(True)), favorite_propensity=rate(is_saved),
                 ordinary_propensity=rate(~is_saved), repeat_propensity=rate(repeated),
                 once_propensity=rate((~is_saved) & (c("n_views") == 1)),
                 night_propensity=rate((c("last") % ev.DAY) >= ev.DAY*3 // 4),
                 previous_repeats=repeated.mean(), old_saved_visits=(c("first_save") < day).fill_null(False).mean(),
                 prior_pairs=_log(past_day.sum()), prior_saves=_log((past_day & is_saved).sum()),
                 category_days=_log(day.n_unique()), daily_count=_log(pl.len() / day.n_unique()),
                 return_count=_log((past_day & returned).sum()), current_share=(~past_day).mean(),
                 active_today=_log((~past_day).sum()),
             ))
    timing = (events.group_by(GROUP)
              .agg(last_action_gap=_age(age.min()),
                   switches=(c("prev_category") != c("catalog_cat")).fill_null(False).mean(),
                   fast_rate=(c("delta") < 4).filter(view).mean(),
                   linger_rate=c("delta").is_between(30, 299).filter(view).mean(),
                   recent_activity=_log((age < HOUR//2).sum()),
                   historical_saves=save.mean(),
                   deep_sessions=(c("delta") > 1800).sum() / pl.len()))
    users = daily.join(global_stats, on=buyer).join(timing, on=GROUP)
    item_days = (visits.group_by(PAIR)
                 .agg(pair_transitions=_log((returned & past_day).sum()),
                      pair_repeat_rate=rate(pl.lit(True)),
                      after_save_days=_log((day > c("first_save")).sum()),
                      days_ago_first=_log(cutoff // ev.DAY - day.min()),
                      longest_interval=_log((c("next_day") - day).max()),
                      visits_today=_log(c("n_views").filter(~past_day).sum()),
                      viewed_yesterday=(day == cutoff // ev.DAY - 2).any()))
    until = c("delta")
    duration = until.clip(0, 300)
    details = (events.group_by(PAIR)
               .agg(short_dwell=(until < 4).filter(view).last(),
                    reading=until.is_between(20, 180).filter(view).last(),
                    dwell_raw=_log(duration.filter(view).last()),
                    dwell_sum_raw=_log(duration.filter(view).sum()),
                    refreshed=(c("next_item") == c("item_id")).sum(),
                    after_save=_age(t.max() - t.filter(save).min()),
                    save_from_open=_age(t.filter(save).min() - t.min()),
                    saved_age=_age(cutoff - t.filter(save).min()),
                    save_dwell=_log(duration.filter(save).last()),
                    final_action=until.last().is_null(),
                    trailing_pause=(until.last() > 1800), long_click=(duration >= 60).filter(view).any()))
    items = item_days.join(details, on=PAIR)
    return (users.with_columns(pl.exclude(GROUP).cast(pl.Float32).fill_null(0.)),
            items.with_columns(pl.exclude(PAIR).cast(pl.Float32).fill_null(0.)))


def prepare(cache, data, days, output):
    output.mkdir(exist_ok=True, parents=True)
    queries = {}
    for day in days:
        if not -21 <= day <= -1:
            raise ValueError("Invalid day")
        seeds = ev.requests(ev.views(cache, day-1), day * ev.DAY, 5000)
        queries[day] = seeds.select(GROUP).unique()
    chosen = pl.concat(list(queries.values())).select("user_id").unique().lazy()
    catalog = pl.scan_parquet(data / "catalog.parquet").select("item_id", catalog_cat="microcat_id")
    raw = (pl.scan_parquet(data / "history.parquet").select(*PAIR, TIME, "event_type")
           .filter(c(TIME) < max(days) * ev.DAY)
           .join(chosen, on="user_id", how="semi").join(catalog, on="item_id", how="left")
           .collect(engine="streaming"))
    for day, groups in queries.items():
        users, items = profiles(raw, groups, day * ev.DAY)
        if users.height != groups.height:
            raise ValueError("Missing buyer history")
        users.write_parquet(output / f"habit_users_{day}.parquet")
        items.write_parquet(output / f"habit_items_{day}.parquet")
        print(day, users.height, items.height, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("habits"))
    parser.add_argument("--days", nargs="+", type=int, required=True)
    prepare(**vars(parser.parse_args()))
