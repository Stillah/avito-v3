"""Pre-cutoff features for fixed-budget ALS and recent-view reranking."""

import polars as pl

from src.candgen.session import SOURCE_K, SOURCES
from src.evaluate import DAY, GROUP, PAIR, TIME
from src.metrics import MAX_K

c = pl.col
QUERY = ["user_id", "catalog_cat", "anchor_item_id"]
HOUR = DAY // 24


def candidate_pool(seeds, als, history, neighbors=None, *, selected=None, ppr=None):
    """Deduplicate by request after separately removing anchors and applying source limits."""
    queries = seeds.with_row_index("query")
    keys = ["query", "item_id"]
    ranks = (
        queries.join(als.select(*GROUP, "ids", "scores"), on=GROUP, how="inner")
        .explode("ids", "scores")
        .rename({"ids": "item_id", "scores": "als_score"})
        .filter(c("item_id") != c("anchor_item_id"))
        .with_columns(als_pos=c("item_id").cum_count().over("query"))
        .filter(c("als_pos") <= MAX_K)
    )
    recent = (
        queries.join(history, on=GROUP, how="inner")
        .explode("ids")
        .rename({"ids": "item_id"})
        .filter(c("item_id") != c("anchor_item_id"))
        .with_columns(recent_pos=c("item_id").cum_count().over("query"))
    )
    extra_keys = [recent.filter(c("recent_pos") <= SOURCE_K).select(keys)]
    matches = {}
    for source in SOURCES:
        if neighbors is None:
            continue
        frame = (
            queries.join(neighbors[source], on=GROUP, how="inner")
            .explode("ids", "scores")
            .rename({"ids": "item_id", "scores": source + "_score"})
            .filter(c("item_id") != c("anchor_item_id"))
            .with_columns(c("item_id").cum_count().over("query").alias(source + "_pos"))
            .filter(c(source + "_pos") <= SOURCE_K)
            .select(*keys, source + "_score", source + "_pos")
        )
        matches[source] = frame
        extra_keys.append(frame.select(keys))

    if selected is None:
        wanted = pl.concat(extra_keys).unique()
    else:
        if ppr is None:
            raise ValueError("A selected PageRank blend requires its PageRank scores")
        wanted = (
            queries.join(selected, on=QUERY, validate="1:1")
            .explode("ids")
            .filter(c("ids").is_not_null())
            .select("query", item_id="ids")
        )
        ranks = ranks.join(wanted, on=keys, how="semi")
    extra = wanted.join(ranks.select(keys), on=keys, how="anti").join(
        queries, on="query", how="left"
    )
    if extra.height:
        if not {"observed_ids", "observed_scores"} <= set(als.columns):
            raise ValueError(
                "Regenerate ALS candidates with scores for external listings"
            )
        observed = (
            als.select(*GROUP, "observed_ids", "observed_scores")
            .explode("observed_ids", "observed_scores")
            .rename({"observed_ids": "item_id", "observed_scores": "als_score"})
        )
        extra = extra.join(observed, on=[*GROUP, "item_id"], how="left", validate="m:1")
    pool = pl.concat([ranks, extra], how="diagonal").join(
        recent.select(*keys, "recent_pos"), on=keys, how="left"
    )
    if selected is not None:
        graph = (
            queries.join(ppr.select(*QUERY, "ids", "scores"), on=QUERY, validate="1:1")
            .explode("ids", "scores")
            .filter(c("ids").is_not_null())
            .select(
                "query",
                item_id="ids",
                ppr_score="scores",
                ppr_pos=c("ids").cum_count().over("query"),
            )
        )
        pool = pool.join(graph, on=keys, how="left", validate="1:1")
        # The saved ALS folds predate PageRank. A PPR-only item outside the
        # stored ALS scores has an unknown dot product, distinct from zero.
        if pool.filter(c("als_score").is_null() & c("ppr_score").is_null()).height:
            raise ValueError("Missing both ALS and PPR scores")
        pool = pool.with_columns(
            als_score_missing=c("als_score").is_null(),
            als_score=c("als_score").fill_null(0),
        )
    if pool["als_score"].null_count() or not pool["als_score"].is_finite().all():
        raise ValueError("Every ranking candidate must have a finite ALS score")
    for source in SOURCES:
        if source in matches:
            pool = pool.join(matches[source], on=keys, how="left")
        else:
            pool = pool.with_columns(
                pl.lit(None, dtype=pl.Float32).alias(source + "_score"),
                pl.lit(None, dtype=pl.UInt32).alias(source + "_pos"),
            )
    return pool


def buyer_stats(buyers, catalog, cutoff):
    is_view = c("event_type") == "view"
    t = c(TIME)
    stats = buyers.group_by(PAIR).agg(
        views=is_view.sum(),
        views_today=(is_view & (t >= cutoff - DAY)).sum(),
        favorites=(~is_view).sum(),
        last_event=t.max(),
        first_event=t.min(),
        active_days=(t // DAY).n_unique(),
    )
    geo = (
        buyers.filter(is_view)
        .join(catalog, on="item_id", how="left")
        .group_by(*GROUP, "region_id", "location_id")
        .len()
        .with_columns(
            region_views=c("len").sum().over(*GROUP, "region_id"),
            buyer_views=c("len").sum().over(GROUP),
        )
    )
    locations = geo.select(
        *GROUP, "location_id", "region_id", loc_share=c("len") / c("buyer_views")
    )
    regions = geo.select(
        *GROUP, "region_id", region_share=c("region_views") / c("buyer_views")
    ).unique()
    return stats, locations, regions


def listing_stats(events, ids, cutoff):
    t = c(TIME)
    viewed = c("event_type") == "view"
    return (
        events.join(ids.lazy(), on="item_id", how="semi")
        .group_by("item_id")
        .agg(
            popularity=viewed.sum(),
            views_24h=(viewed & (t >= cutoff - DAY)).sum(),
            views_6h=(viewed & (t >= cutoff - 6 * HOUR)).sum(),
            saves=(c("event_type") == "favorite").sum(),
            messages=(c("event_type") == "first_text_message").sum(),
            first_seen=t.min(),
            last_seen=t.max(),
        )
        .collect(engine="streaming")
    )


def co_views(past, seeds, pairs):
    """Count distinct buyers viewing both items, bounding the join on high-activity buyers."""
    anchors = seeds.select(item_id="anchor_item_id").unique()
    visitors = (
        past.join(anchors.lazy(), on="item_id", how="semi")
        .group_by(*GROUP, "item_id")
        .agg(last=c(TIME).max())
        .collect(engine="streaming")
        .sort(["last", "item_id"], descending=[True, False])
        .group_by(GROUP)
        .agg(anchor_item_id=c("item_id").head(10))
        .explode("anchor_item_id")
    )
    # The last 100 distinct views per buyer/category keep the expansion bounded.
    other = (
        past.join(visitors.select(GROUP).unique().lazy(), on=GROUP, how="semi")
        .group_by(*GROUP, "item_id")
        .agg(last=c(TIME).max())
        .collect(engine="streaming")
        .sort(["last", "item_id"], descending=[True, False])
        .group_by(GROUP)
        .agg(c("item_id").head(100))
        .explode("item_id")
    )
    keys = ["anchor_item_id", "item_id"]
    return (
        visitors.join(other, on=GROUP)
        .select(keys)
        .join(pairs, on=keys, how="semi")
        .group_by(keys)
        .len(name="co_views")
    )


FEATURES = [
    "als_score",
    "als_strength",
    "outside_als_top500",
    "log_position",
    "seen",
    "log_recent",
    "view_count",
    "today_count",
    "saved",
    "days",
    "recency",
    "span",
    "anchor_distance",
    "after_anchor",
    "same_location",
    "same_region",
    "location_share",
    "region_share",
    "log_views",
    "log_views_24h",
    "log_views_6h",
    "log_saves",
    "log_messages",
    "age",
    "freshness",
    "trend",
    "favorite_rate",
    "contact_rate",
    "log_co_views",
    "co_view_fraction",
    *[name + suffix for name in SOURCES for suffix in ("_score", "_rank_weight")],
]


PPR_FEATURES = [*FEATURES, "ppr_score", "ppr_rank_weight", "als_score_missing"]


def build_features(pool, seeds, window, past, catalog_path, cutoff):
    """Return only query keys, source positions and model features. No labels."""
    groups = seeds.select(GROUP).unique()
    buyers = (
        window.join(groups.lazy(), on=GROUP, how="semi")
        .filter(c("event_type").is_in(["view", "favorite"]))
        .collect(engine="streaming")
    )
    # Include views outside the pool in the buyer's location distribution.
    ids = pl.concat([pool.select("item_id"), buyers.select("item_id")]).unique()
    catalog = (
        pl.scan_parquet(catalog_path)
        .select("item_id", "location_id", "region_id")
        .join(ids.lazy(), on="item_id", how="semi")
        .collect(engine="streaming")
    )
    people, locations, regions = buyer_stats(buyers, catalog, cutoff)
    items = listing_stats(window, ids, cutoff)
    together = co_views(past, seeds, pool.select("anchor_item_id", "item_id").unique())
    anchors = catalog.select(
        anchor_item_id="item_id", anchor_loc="location_id", anchor_region="region_id"
    )
    frame = (
        pool.join(people, on=PAIR, how="left")
        .join(catalog, on="item_id", how="left")
        .join(anchors, on="anchor_item_id", how="left")
        .join(locations, on=[*GROUP, "location_id", "region_id"], how="left")
        .join(regions, on=[*GROUP, "region_id"], how="left")
        .join(items, on="item_id", how="left")
        .join(together, on=["anchor_item_id", "item_id"], how="left")
    )

    # Keep the dense numeric inputs on similar scales, including for rare events.
    def elapsed(delta):
        return (delta / 60_000_000).log1p() / 10

    popularity = c("popularity")
    score = c("als_score")
    delta = c("last_event") - c("anchor_view_offset_us")
    top = score.max().over("query").clip(lower_bound=1e-5)
    graph_features = []
    if "ppr_pos" in frame.columns:
        graph_features = [
            (c("ppr_score") * 10_000).log1p().alias("ppr_score"),
            (60.0 / (60 + c("ppr_pos"))).alias("ppr_rank_weight"),
            c("als_score_missing"),
        ]
    data = frame.select(
        *graph_features,
        "query",
        *QUERY,
        "item_id",
        "als_pos",
        "recent_pos",
        *[c(name + "_score").log1p() for name in SOURCES],
        *[
            (60.0 / (60 + c(name + "_pos"))).alias(name + "_rank_weight")
            for name in SOURCES
        ],
        als_score=score,
        als_strength=(score / top).clip(-1, 1),
        outside_als_top500=c("als_pos").is_null(),
        log_position=c("als_pos").fill_null(MAX_K + 1).log() / 6,
        seen=c("recent_pos").is_not_null(),
        log_recent=c("recent_pos").fill_null(MAX_K + 1).log() / 6,
        view_count=c("views").log1p() / 3,
        today_count=c("views_today").log1p() / 3,
        saved=c("favorites") > 0,
        days=c("active_days") / 7,
        recency=elapsed(cutoff - c("last_event")).fill_null(1),
        span=elapsed(c("last_event") - c("first_event")),
        anchor_distance=elapsed(delta.abs()).fill_null(1),
        after_anchor=delta > 0,
        same_location=c("location_id") == c("anchor_loc"),
        same_region=c("region_id") == c("anchor_region"),
        location_share=c("loc_share"),
        region_share=c("region_share"),
        log_views=popularity.log1p() / 6,
        log_views_24h=c("views_24h").log1p() / 5,
        log_views_6h=c("views_6h").log1p() / 4,
        log_saves=c("saves").log1p() / 4,
        log_messages=c("messages").log1p() / 3,
        age=elapsed(cutoff - c("first_seen")),
        freshness=elapsed(cutoff - c("last_seen")),
        trend=c("views_24h") / (popularity + 1),
        favorite_rate=(c("saves") / (popularity + 5)).clip(upper_bound=1),
        contact_rate=(c("messages") / (popularity + 5)).clip(upper_bound=1),
        log_co_views=c("co_views").log1p() / 3,
        co_view_fraction=c("co_views") / (popularity + 2),
    )
    columns = PPR_FEATURES if graph_features else FEATURES
    return data.with_columns(c(columns).cast(pl.Float32).fill_null(0.0))
