"""Retrieve listings from the browsing paths of similar buyers at each cutoff."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from src import evaluate as ev
from src.candgen.factorization import _top_indices
from src.candgen.session import _expand

c = pl.col
HOUR = ev.DAY // 24
FIELDS = ["peer_vote", "peer_fraction", "peer_peak", "peer_count", "peer_multi",
          "peer_max_common", "peer_save", "peer_fresh", "peer_recent", "peer_focus",
          "peer_forward", "peer_same_session", "peer_after", "peer_after_save",
          "peer_before", "peer_strength", "peer_activity", "peer_speed"]
SCHEMA = {**dict.fromkeys([*ev.GROUP, "item_id"], pl.Int32), **dict.fromkeys(FIELDS, pl.Float32)}


def aggregate(events, cutoff):
    t = c(ev.TIME)
    return (events.filter(t < cutoff)
            .group_by(*ev.GROUP, "item_id")
            .agg(first=t.min(), last=t.max(), views=pl.len(),
                 saved=(c("event_type") == "favorite").any(),
                 contact=(c("event_type") == "first_text_message").any())
            .collect(engine="streaming"))


class PeerPaths:
    """One index per microcategory. Each other buyer votes at most once per listing."""

    def __init__(self, edges, cutoff):
        rows = (edges.sort(["user_id", "last", "item_id"], descending=[False, True, False])
                .with_columns(pos=c("item_id").cum_count().over("user_id"))
                .filter(c("pos") <= 256))
        self.users, self.u, counts = np.unique(rows["user_id"].to_numpy(), return_inverse=True,
                                               return_counts=True)
        self.bounds = np.r_[0, counts.cumsum()]
        self.items, self.i, degree = np.unique(rows["item_id"].to_numpy(), return_inverse=True,
                                              return_counts=True)
        self.degree = degree
        self.age = ((cutoff - rows["last"].to_numpy()) / HOUR).astype(np.float32)
        self.first_age = ((cutoff - rows["first"].to_numpy()) / HOUR).astype(np.float32)
        self.saved = rows["saved"].to_numpy()
        self.intent = (1 + self.saved * 2.0 + rows["contact"].to_numpy() * 3.0
                       + np.log(rows["views"].to_numpy())).astype(np.float32)
        self.postings = np.lexsort((self.age, self.i))
        self.offset = np.r_[0, degree.cumsum()]
        self.norm = np.sqrt(10.0 + counts)

    def query(self, uid, exclude, limit=750):
        user = np.searchsorted(self.users, uid)
        if user == len(self.users) or self.users[user] != uid:
            raise ValueError("Unknown history")
        start, stop = self.bounds[user:user + 2]
        context = np.arange(start, min(start + 96, stop))
        items = self.i[context]
        a = self.offset[items]
        n = np.minimum(640, self.degree[items])
        source = np.repeat(context, n)
        idx = self.postings[np.arange(len(source)) + np.repeat(a - n.cumsum() + n, n)]
        other = self.u[idx] != user
        if not other.any():
            return None
        src, idx = source[other], idx[other]
        peers, p, num = np.unique(self.u[idx], return_inverse=True, return_counts=True)

        # Two timelines. Overlap with the query buyer is stronger on recent, rare
        # listings. For a peer, track the most recent common listing and the one
        # that occurs latest on the query buyer's own path.
        affinity = (np.exp2(-self.age[src] / 60 - self.age[idx] / 96)
                    * (self.intent[src] * self.intent[idx]) ** 0.27
                    / ((4 + self.degree[self.i[src]]) ** 0.42 * (1 + src - start) ** 0.18))
        similarity = np.bincount(p, weights=affinity) * num ** 0.25 / self.norm[peers]
        keep = _top_indices(similarity, 256)
        recent = np.full(len(peers), np.inf)
        np.minimum.at(recent, p, self.age[idx])
        # Source rows follow the query's reverse chronological order.
        landmark = np.full(len(peers), len(p))
        np.minimum.at(landmark, p, np.arange(len(p)))
        boundary = self.age[idx[landmark]]
        rows, parent = _expand(self.bounds, peers[keep])
        source = keep[parent]
        lag = boundary[source] - self.age[rows]
        after = self.first_age[rows] < recent[source]
        power = similarity[source] ** 1.7
        mass = np.sum(similarity[keep] ** 1.7)
        age = self.age[rows]
        freshness = np.exp2(-age / 30)
        strength = self.intent[rows] ** 0.4
        forward = np.exp2(-np.abs(lag) / 1.5) * (lag > 0)
        focus = np.exp2(-np.abs(lag) / 0.1)
        vote = power * strength * freshness
        raw = vote * (1 + 0.8 * after + 0.55 * forward + 0.25 * focus)
        ids, col, counts = np.unique(self.i[rows], return_inverse=True, return_counts=True)
        def total(x):
            return np.bincount(col, weights=x)
        ranking = total(raw)
        if exclude:
            ranking[np.isin(self.items[ids], exclude)] = -np.inf
        top = _top_indices(ranking, limit)
        if not len(top):
            return None
        peak = np.zeros(len(ids))
        np.maximum.at(peak, col, similarity[source])
        common = np.zeros(len(ids))
        np.maximum.at(common, col, num[source])
        denom = total(power) + 1e-15
        values = [
            np.log1p(10000 * ranking[top]), denom[top] / mass, peak[top], np.log1p(counts[top]),
            total(num[source] >= 2)[top] / counts[top], np.log1p(common[top]),
            *[(total(power * value) / denom)[top] for value in (
                self.saved[rows], freshness, age < 6, focus, forward, np.abs(lag) < 0.5,
                after, after & self.saved[rows], lag < 0, strength, np.log1p(self.norm[peers[source]]),
                np.exp2(-np.abs(lag) / 24))],
        ]
        return self.items[ids[top]], np.column_stack(values).astype(np.float32)


def paths(window, groups, contacts, cutoff, limit=750):
    parts = aggregate(window, cutoff).partition_by("catalog_cat", include_key=False, as_dict=True)
    blocked = dict(contacts.group_by("user_id").agg("item_id").iter_rows())
    for (cat,), queries in groups.sort(ev.GROUP).group_by("catalog_cat", maintain_order=True):
        index = PeerPaths(parts.pop((cat,)), cutoff)
        users, items, data = [], [], []
        for uid in queries["user_id"]:
            out = index.query(uid, blocked.get(uid), limit)
            if out is None:
                continue
            ids, table = out
            users.append(np.full(len(ids), uid, dtype=np.int32))
            items.append(ids)
            data.append(table)
        if data:
            values = np.concatenate(data)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite peer signals")
            yield pl.DataFrame(dict(user_id=np.concatenate(users), catalog_cat=np.full(len(values), cat),
                                    item_id=np.concatenate(items),
                                    **dict(zip(FIELDS, values.T, strict=True))), schema=SCHEMA)
        del index


def prepare(cache, output, day):
    if not -21 <= day <= -1:
        raise ValueError("Expected seven days of history")
    start = perf_counter()
    seeds, window, past, groups, blocked = ev.fold_inputs(cache, day, 5000, 7)
    frame = pl.concat(paths(window, groups, blocked, day * ev.DAY))
    output.mkdir(exist_ok=True, parents=True)
    frame.write_parquet(output / f"peers_{day}.parquet", compression="zstd", compression_level=1)
    ranked = frame.group_by(ev.GROUP).agg(ids=c("item_id").head(501))
    ev.validate(ranked, window, blocked)
    print("Peer paths", day, frame.height, round(perf_counter()-start, 2), flush=True)
    if day >= -8:
        truth = ev.eligible_views(ev.views(cache, day), groups, blocked)
        history = ev.history_lists(ev.eligible_views(past, groups, blocked))
        scores = ev.score(seeds, ranked, truth, history)
        print(day, scores["ndcg_at_10"], scores["recall_at_100"], scores["unseen_recall_at_100"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("peers"))
    parser.add_argument("--days", type=int, nargs="+", required=True)
    args = parser.parse_args()
    for day in args.days:
        prepare(args.cache, args.output, day)
