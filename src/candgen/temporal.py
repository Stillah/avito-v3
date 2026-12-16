"""Time-decayed buyer neighbors and geographic trend retrieval for next-day views."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from src import evaluate as ev
from src.candgen.factorization import _top_indices

c = pl.col
HOUR = ev.DAY // 24
SOURCES = ("neighbor", "recent_neighbor", "local_trend")
SCHEMA = {"user_id": pl.Int32, "catalog_cat": pl.Int32, "ids": pl.List(pl.Int32),
          "scores": pl.List(pl.Float32)}


def _top_vector(matrix, row, item_ids, blocked, limit):
    a, b = matrix.indptr[row:row + 2]
    cols = matrix.indices[a:b]
    values = matrix.data[a:b]
    valid = values > 0
    if blocked:
        valid &= ~np.isin(item_ids[cols], blocked)
    ids, scores = item_ids[cols[valid]], values[valid]
    keep = _top_indices(scores, limit)
    return ids[keep].tolist(), scores[keep].tolist()


def _neighbors(edges, requests, excluded, cutoff, limit):
    # Cap long histories for similarity only. All pre-cutoff contacts remain blocked.
    sorted_edges = (edges.sort(["user_id", "last", "item_id"], descending=[False, True, False])
                    .with_columns(position=c("item_id").cum_count().over("user_id"))
                    .filter(c("position") <= 128))
    users, u = np.unique(sorted_edges["user_id"].to_numpy(), return_inverse=True)
    items, i = np.unique(sorted_edges["item_id"].to_numpy(), return_inverse=True)
    shape = len(users), len(items)
    age = ((cutoff - sorted_edges["last"].to_numpy()) / HOUR).astype(np.float32)
    pos = sorted_edges["position"].to_numpy().astype(np.float32)
    freq = np.bincount(i).astype(np.float32)
    interest = np.log1p(sorted_edges["strength"].to_numpy().astype(np.float32))
    affinity = np.sqrt(interest) * np.exp2(-age / 72) / np.power(pos, 0.2)
    affinity /= np.power(freq[i] + 3, 0.23)
    degree = np.bincount(u, weights=affinity ** 2).astype(np.float32)
    affinity /= np.sqrt(0.5 + degree[u])
    graph = csr_matrix((affinity, (u, i)), shape=shape)
    graph_t = graph.T.tocsr()
    normal = csr_matrix((np.exp2(-age / 72) * interest, (u, i)), shape=shape)
    fresh = csr_matrix((np.exp2(-age / 12) * np.sqrt(interest), (u, i)), shape=shape)
    for batch in requests.iter_slices(128):
        buyers = batch["user_id"].to_numpy()
        idx = np.searchsorted(users, buyers)
        if np.any(idx == len(users)) or not np.array_equal(users[idx], buyers):
            raise ValueError("Unknown query buyer")
        sim = graph[idx] @ graph_t
        sim.sort_indices()
        for row, source in enumerate(idx):
            left, right = sim.indptr[row:row + 2]
            scores = sim.data[left:right]
            scores[sim.indices[left:right] == source] = 0
            if scores.size > 160:
                keep = _top_indices(scores, 160)
                selected = scores[keep]
                scores[:] = 0
                scores[keep] = selected
        sim.eliminate_zeros()
        sim.data **= 1.5
        for name, votes in (("neighbor", normal), ("recent_neighbor", fresh)):
            result = sim @ votes
            result.sort_indices()
            for row, uid in enumerate(buyers.tolist()):
                ids, scores = _top_vector(result, row, items, excluded.get(uid), limit)
                yield name, uid, ids, scores


def _trends(edges, catalog, queries, cutoff, excluded, limit):
    # Compare a listing's last six hours with the preceding part of the day.
    age = (cutoff - c("last")) / HOUR
    stats = (edges.group_by("item_id").agg(
        audience=pl.len(), views6=(age <= 6).sum(), views24=(age <= 24).sum(),
        last=c("last").max(), first=c("first").min(),
        demand=pl.when(age <= 24).then(c("strength").clip(1, 4)).otherwise(0).sum())
        .filter(c("views24") > 0)
        .join(catalog, on="item_id", how="inner")
        .with_columns(velocity=(c("views6") + 0.25*c("views24") + 0.15*c("demand"))
                      / (c("audience") + 5).pow(0.35)
                      * pl.lit(2.0).pow((c("last") - cutoff) / (8 * HOUR))
                      * (1.0 + 0.6 * (c("first") > cutoff - ev.DAY)))
        .sort(["velocity", "item_id"], descending=[True, False]))
    profiles = (edges.join(queries, on="user_id", how="semi")
                .join(catalog, on="item_id", how="inner")
                .with_columns(weight=pl.lit(2.0).pow((c("last") - cutoff) / (ev.DAY * 2))))
    scores = {uid: {} for uid in queries["user_id"]}
    for geo, scale in (("location_id", 1.0), ("region_id", 0.4)):
        prefs = (profiles.group_by("user_id", geo).agg(c("weight").sum())
                 .with_columns(share=c("weight") / c("weight").sum().over("user_id"))
                 .sort(["share", geo], descending=[True, False])
                 .group_by("user_id").head(3))
        top = (stats.join(prefs.select(geo).unique(), on=geo, how="semi", maintain_order="left")
               .group_by(geo).agg(c("item_id").head(limit), c("velocity").head(limit)))
        for uid, share, ids, values in (prefs.join(top, on=geo)
                                      .select("user_id", "share", "item_id", "velocity").iter_rows()):
            row = scores[uid]
            for item, val in zip(ids, values):
                row[item] = row.get(item, 0.0) + scale * share * val
    for uid, row in scores.items():
        for item in excluded.get(uid, ()):
            row.pop(item, None)
        ids = sorted(row, key=lambda item: (-row[item], item))[:limit]
        yield uid, ids, [row[i] for i in ids]


def recommend(window, groups, contacts, catalog_path, cutoff, limit=201):
    events = (window.filter(c(ev.TIME) < cutoff, c("event_type").is_in(["view", "favorite"]))
              .group_by(*ev.GROUP, "item_id")
              .agg(first=c(ev.TIME).min(), last=c(ev.TIME).max(),
                   strength=pl.len() + 3 * (c("event_type") == "favorite").sum())
              .collect(engine="streaming"))
    parts = events.partition_by("catalog_cat", as_dict=True, include_key=False)
    del events
    table = (pl.scan_parquet(catalog_path)
             .select("item_id", "location_id", "region_id", catalog_cat="microcat_id")
             .collect(engine="streaming").partition_by("catalog_cat", as_dict=True, include_key=False))
    blocked = dict(contacts.group_by("user_id").agg("item_id").iter_rows())
    output = {name: [] for name in SOURCES}
    for key, queries in groups.group_by("catalog_cat"):
        cat, = key
        edges, catalog = parts.pop(key), table.pop(key)
        rows = {name: [] for name in SOURCES}
        for name, uid, ids, scores in _neighbors(edges, queries, blocked, cutoff, limit):
            rows[name].append((uid, cat, ids, scores))
        for uid, ids, scores in _trends(edges, catalog, queries, cutoff, blocked, limit):
            rows["local_trend"].append((uid, cat, ids, scores))
        for name in SOURCES:
            output[name].append(pl.DataFrame(rows[name], schema=SCHEMA, orient="row"))
    return {name: pl.concat(data).sort(ev.GROUP) for name, data in output.items()}


def run(cache, data, output, days, limit=5000):
    output.mkdir(parents=True, exist_ok=True)
    for day in days:
        depth = min(7, day + 28)
        seeds, window, past, groups, contacts = ev.fold_inputs(cache, day, limit, depth)
        ranked = recommend(window, groups, contacts, data / "catalog.parquet", day * ev.DAY)
        history = ev.history_lists(ev.eligible_views(past, groups, contacts))
        truth = ev.eligible_views(ev.views(cache, day), groups, contacts)
        for name, frame in ranked.items():
            ev.validate(frame, window, contacts)
            if frame.height != groups.height or groups.join(frame, on=ev.GROUP, how="anti").height:
                raise ValueError("Missing query")
            frame.write_parquet(output / f"{name}_{day}.parquet")
            score = ev.score(seeds, frame, truth, history)
            print(day, name, score["ndcg_at_10"], score["recall_at_100"],
                  score["unseen_recall_at_100"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("temporal"))
    parser.add_argument("--days", type=int, nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=5000)
    run(**vars(parser.parse_args()))
