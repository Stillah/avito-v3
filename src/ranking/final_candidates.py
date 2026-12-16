"""Day-zero sources for the official requests with the same seven-day feature window."""

import argparse
from pathlib import Path
from time import perf_counter

import polars as pl

from src import evaluate as ev
from src.candgen import als, ppr, session
from src.ranking.features import QUERY


def official_requests(data, filename="requests.parquet"):
    requests = pl.read_parquet(data / filename)
    if (
        requests["request_id"].null_count()
        or requests["request_id"].n_unique() != requests.height
    ):
        raise ValueError("Every request needs a unique request_id")
    items = (
        pl.scan_parquet(data / "catalog.parquet")
        .select(anchor_item_id="item_id", catalog_cat="microcat_id")
        .join(requests.select("anchor_item_id").lazy(), on="anchor_item_id", how="semi")
        .collect(engine="streaming")
    )
    frame = requests.join(
        items, on="anchor_item_id", how="left", validate="m:1", maintain_order="left"
    )
    if (
        frame["catalog_cat"].null_count()
        or frame.select(QUERY).n_unique() != frame.height
    ):
        raise ValueError("Unknown or ambiguous official anchor")
    if (
        not frame["anchor_view_offset_us"]
        .is_between(-ev.DAY // 4, 0, closed="left")
        .all()
    ):
        raise ValueError("Unexpected anchor timestamp")
    return frame


def inputs(data, cache, requests=None):
    if requests is None:
        requests = official_requests(data)
    window = pl.concat([ev.events(cache, day) for day in range(-7, 0)])
    past = window.filter(pl.col("event_type") == "view").select(
        *ev.GROUP, "item_id", ev.TIME
    )
    groups = requests.select(ev.GROUP).unique()
    contacts = (
        pl.scan_parquet(cache / "contacts.parquet")
        .filter(pl.col("first_message") < 0)
        .select(ev.PAIR)
        .join(groups.select("user_id").lazy(), on="user_id", how="semi")
        .collect(engine="streaming")
    )
    return requests, window, past, groups, contacts


def generate(data, cache, output, source, device):
    started = perf_counter()
    requests, window, past, groups, contacts = inputs(data, cache)
    output.mkdir(parents=True, exist_ok=True)
    print(source, requests.height, groups.height, requests.schema, flush=True)
    frames = sources(requests, window, past, groups, contacts, source, device)
    for name, frame in frames.items():
        if name != "recent":
            ev.validate(frame, window, contacts)
        frame.write_parquet(output / f"official_{name}.parquet")
        print(name, frame.height, round(perf_counter() - started, 1), flush=True)


def sources(requests, window, past, groups, contacts, source, device):
    if source == "ppr":
        return {
            "ppr": ppr.recommend(window, requests, contacts, cutoff=0, device=device)[0]
        }
    history = ev.history_lists(ev.eligible_views(past, groups, contacts))
    frames = session.recommend(past, groups, contacts, history, 0)
    # Keep the extra score inventory compact on the full request set.
    extra = (
        pl.concat([f.select(*ev.GROUP, "ids") for f in frames.values()])
        .explode("ids")
        .drop_nulls("ids")
        .group_by(ev.GROUP)
        .agg(pl.col("ids").unique().sort())
    )
    frames["als"] = als.recommend(
        window,
        groups,
        contacts,
        cutoff=0,
        factors=256,
        seed=42,
        device=device,
        return_scores=True,
        score_items={(u, c): ids for u, c, ids in extra.iter_rows()},
    )
    frames["recent"] = history
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("official_sources"))
    parser.add_argument("--source", choices=("ppr", "collaborative"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    generate(args.data, args.cache, args.output, args.source, args.device)
