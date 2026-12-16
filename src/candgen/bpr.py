"""Category-specific Bayesian Personalized Ranking for implicit views."""

import numpy as np

from src.candgen.factorization import rank_factors, top_items


def sample_negatives(users, items, n_items, rng):
    """Uniformly sample one unseen item per sorted, distinct (user, item) edge.

    Number all matrix cells in row order, then remove observed cells. Binary
    search inserts the skipped cells back into a sampled index. This also
    handles dense rows without rejection loops. Skip completely observed rows.
    """
    counts = np.bincount(users)
    available = n_items - counts
    edges = np.flatnonzero(available[users])
    rows = users[edges]
    starts = np.cumsum(available) - available
    draws = starts[rows] + rng.integers(available[rows])
    blocked = users.astype(np.int64) * n_items + items - np.arange(len(items))
    negatives = (draws + np.searchsorted(blocked, draws, side="right")) % n_items
    return edges, negatives


def fit(users, items, factors, epochs, rng, learning_rate=0.15, regularization=0.01):
    """Maximize log sigmoid(p_u · (q_i - q_j)) with L2-regularized minibatch SGD."""
    def initialize(n):
        return rng.standard_normal((n, factors), dtype=np.float32) * 0.15

    p = initialize(int(users.max()) + 1)
    q = initialize(int(items.max()) + 1)
    columns = np.arange(factors)

    def update(matrix, rows, delta):
        # NumPy has a fast 1D scatter path. Accumulate repeated rows in order.
        indices = rows[:, None] * factors + columns
        np.add.at(matrix.ravel(), indices.ravel(), delta.ravel())

    for _ in range(epochs):
        edges, negatives = sample_negatives(users, items, len(q), rng)
        order = rng.permutation(len(edges))
        for start in range(0, len(order), 2048):
            batch = order[start:start + 2048]
            edge = edges[batch]
            u, i, j = users[edge], items[edge], negatives[batch]
            buyer, pos, neg = p[u], q[i], q[j]
            diff = pos - neg
            margin = np.einsum("ij,ij->i", buyer, diff)
            gradient = (1 / (1 + np.exp(margin.clip(-60, 60))))[:, None]
            update(p, u, learning_rate * (gradient * diff - regularization * buyer))
            update(q, i, learning_rate * (gradient * buyer - regularization * pos))
            update(q, j, learning_rate * (-gradient * buyer - regularization * neg))
    return p, q


def recommend(past, groups, contacts, *, epochs=8, factors=16, seed=42, timings=None):
    """Train on unique views and keep previously viewed items eligible."""
    def train(users, items, part, category_seed):
        return fit(users, items, factors, epochs, np.random.default_rng(category_seed))

    return rank_factors(past.select("catalog_cat", "user_id", "item_id"), groups,
                        contacts, train, seed, timings)
