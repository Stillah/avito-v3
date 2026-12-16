"""Pre-cutoff signals for repeat visits, fresh inventory and candidate generation."""

import polars as pl

from src import evaluate as ev

HOUR = ev.DAY // 24
c = pl.col
PAIR = ev.PAIR
GROUP = ev.GROUP
TIME = ev.TIME


def _log(expr):
    return expr.clip(lower_bound=0).log1p() / 5.0


def _age(expr):
    return _log(expr / 1_000_000) / 2.5


def buyer_history(events, groups, contacts, cutoff):
    """Build a revisit source from every earlier day, with censored browsing gaps."""
    past = (events.filter(c(TIME) < cutoff)
            .join(groups.select("user_id").unique().lazy(), on="user_id", how="semi")
            .select(*GROUP, "item_id", TIME, "event_type").collect(engine="streaming")
            .sort(["user_id", TIME, "item_id", "event_type"])
            .with_columns(gap=(c(TIME).shift(-1).over("user_id") - c(TIME)) / 1_000_000)
            .with_columns(dwell=pl.when(c("gap") <= 300).then(c("gap")))
            .join(groups, on=GROUP, how="semi", maintain_order="left"))
    t = c(TIME)
    viewed = c("event_type") == "view"
    saved = c("event_type") == "favorite"
    past = past.with_columns(
        seq=pl.int_range(0, pl.len()).over(GROUP),
        revisit=(t.diff().over(PAIR) >= 30 * 60_000_000).fill_null(False),
    )
    group = past.group_by(GROUP).agg(
        last_group=t.max(), group_size=pl.len(),
        buyer_views=_log(viewed.sum()), buyer_items=_log(c("item_id").n_unique()),
        buyer_days=(t // ev.DAY).n_unique() / 28,
        buyer_faves=_log(saved.sum()),
        buyer_messages=_log((c("event_type") == "first_text_message").sum()),
        buyer_return_rate=c("revisit").mean(), buyer_idle=_age(cutoff - t.max()),
        buyer_gap=_log(c("dwell").median()),
        buyer_last_hour=_log((t >= cutoff - HOUR).sum()),
        buyer_last_day=_log((t >= cutoff - ev.DAY).sum()),
    )
    interactions = (past.filter(viewed | saved)
                    .join(contacts, on=PAIR, how="anti", maintain_order="left")
                    .group_by(*GROUP, "item_id")
                    .agg(last=t.max(), first=t.min(), last_seq=c("seq").max(),
                         views=viewed.sum(), saves=saved.sum(),
                         last_save=t.filter(saved).max(), last_view=t.filter(viewed).max(),
                         visits=c("revisit").sum(), active_days=(t // ev.DAY).n_unique(),
                         hours=(t // HOUR).n_unique(),
                         dwell_last=c("dwell").filter(viewed).last(),
                         dwell_max=c("dwell").filter(viewed).max(),
                         dwell_sum=c("dwell").filter(viewed).sum(),
                         dwell_censored=c("dwell").filter(viewed).last().is_null(),
                         hits_hour=(t >= cutoff - HOUR).sum(),
                         hits_day=(t >= cutoff - ev.DAY).sum(),
                         hits_week=(t >= cutoff - 7 * ev.DAY).sum(),
                         last_before_today=t.filter(t < cutoff - ev.DAY).max(),
                         intensity=pl.lit(2.0).pow((t - cutoff) / ev.DAY).sum())
                    .sort(["last", "item_id"], descending=[True, False])
                    .with_columns(recent=c("item_id").cum_count().over(GROUP)))
    source = interactions.group_by(GROUP).agg(ids=c("item_id").head(201))
    group_cols = [key for key in group.columns if key.startswith("buyer_")]
    joined = interactions.join(group.select(*GROUP, "last_group", "group_size"), on=GROUP)
    features = joined.select(
        *PAIR, "last", seen_before=c("views") > 0, has_favorite=c("saves") > 0,
        older_only=c("hits_week") == 0, recent_rank=_log(c("recent")),
        past_views=_log(c("views")), past_saves=_log(c("saves")),
        past_visits=_log(c("visits")), past_days=_log(c("active_days")), past_hours=_log(c("hours")),
        last_interaction=_age(cutoff - c("last")), last_view_age=_age(cutoff - c("last_view")),
        last_save_age=_age(cutoff - c("last_save")), previous_day_age=_age(cutoff - c("last_before_today")),
        last_session_gap=_age(c("last_group") - c("last")),
        events_since=_log(c("group_size").cast(pl.Int64) - c("last_seq") - 1),
        past_span=_age(c("last") - c("first")), past_intensity=_log(c("intensity")),
        hits_hour=_log(c("hits_hour")), hits_day=_log(c("hits_day")), hits_week=_log(c("hits_week")),
        dwell_max=_log(c("dwell_max")), dwell_last=_log(c("dwell_last")),
        dwell_sum=_log(c("dwell_sum")), dwell_censored=c("dwell_censored"),
    )
    return source, features, group.select(*GROUP, *group_cols)


def listing_profiles(window, catalog_path, cutoff):
    """Include early arrivals, accelerating demand and proximity to recent views."""
    t = c(TIME)
    age = cutoff - t
    view = c("event_type") == "view"
    saves = c("event_type") == "favorite"
    message = c("event_type") == "first_text_message"
    counts = (window.filter(t < cutoff)
              .group_by("item_id").agg(
                  first=t.min(), last=t.max(),
                  views=view.sum(), buyers=c("user_id").n_unique(),
                  saves=saves.sum(), messages=message.sum(),
                  view_1h=(view & (age <= HOUR)).sum(),
                  view_6h=(view & (age <= 6 * HOUR)).sum(),
                  view_24h=(view & (age <= ev.DAY)).sum(),
                  save_6h=(saves & (age <= 6 * HOUR)).sum(),
                  message_6h=(message & (age <= 6 * HOUR)).sum(),
              ).collect(engine="streaming"))
    geo = pl.read_parquet(catalog_path, columns=["item_id", "location_id", "region_id"])
    profile = counts.select(
        "item_id", activity=_log(c("views")), audience=_log(c("buyers")),
        favorites=_log(c("saves")), contacts=_log(c("messages")),
        first_activity=_age(cutoff - c("first")), last_activity=_age(cutoff - c("last")),
        last_hour=_log(c("view_1h")), last_six=_log(c("view_6h")), last_day=_log(c("view_24h")),
        fresh_saves=_log(c("save_6h")), fresh_contacts=_log(c("message_6h")),
        momentum=c("view_6h") / (c("view_24h") + 2), growth=c("view_24h") / (c("views") + 3),
        saves_rate=c("saves") / (c("views") + 8), contact_rate=c("messages") / (c("views") + 8),
        revisit_rate=c("buyers") / (c("views") + 1),
    )
    return geo, profile.with_columns(pl.exclude("item_id").cast(pl.Float32))


def location_profiles(person, geo, cutoff):
    history = (person.select(*PAIR, "last").join(geo, on="item_id")
               .with_columns(weight=pl.lit(2.0).pow((c("last") - cutoff) / (2 * ev.DAY))))
    stats = []
    for kind in ("location", "region"):
        col = kind + "_id"
        counts = (history.group_by("user_id", col).agg(c("weight").sum(), last=c("last").max())
                  .with_columns((c("weight") / c("weight").sum().over("user_id")).alias(kind + "_share"),
                                _age(cutoff - c("last")).alias(kind + "_age"))
                  .drop("last", "weight"))
        stats.append(counts)
    return stats
