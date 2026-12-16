"""Binary ranking metrics for next-day views."""

from math import log2
from statistics import fmean

CUTOFFS = (100, 500)
MAX_K = max(CUTOFFS)
METRICS = ("ndcg_at_10", "ndcg_at_10_nonempty", "recent_recall_at_100") + tuple(
    f"{prefix}_at_{k}"
    for k in CUTOFFS
    for prefix in (
        "recall",
        "seen_recall",
        "unseen_recall",
        "union_recall",
        "incremental_recall",
    )
)
DISCOUNTS = [1 / log2(rank + 1) for rank in range(1, 11)]
IDEAL = [sum(DISCOUNTS[:n]) for n in range(11)]


def _base_metrics(ranked, relevant):
    top = ranked[:MAX_K]
    if len(set(top)) != len(top):
        raise ValueError("Duplicate prediction in top 500")
    dcg = sum(weight for item, weight in zip(top, DISCOUNTS) if item in relevant)
    return dcg / IDEAL[min(10, len(relevant))], relevant.intersection(top[:100])


def request_metrics(ranked, relevant):
    """Every request contributes to NDCG. Recall needs at least one positive."""
    relevant = set(relevant)
    if not relevant:
        return 0.0, None
    ndcg, hits = _base_metrics(ranked, relevant)
    return ndcg, len(hits) / len(relevant)


def retrieval_metrics(ranked, relevant, history):
    """Empty targets contribute zero to NDCG. Segment recall uses nonempty targets."""
    relevant = set(relevant)
    if not relevant:
        return {"ndcg_at_10": 0.0}
    ndcg, hits100 = _base_metrics(ranked, relevant)
    result = {"ndcg_at_10": ndcg, "ndcg_at_10_nonempty": ndcg}
    if history is not None:
        seen = relevant.intersection(history)
        unseen = relevant - seen
        recent_hits = relevant.intersection(history[:100])
        result["recent_recall_at_100"] = len(recent_hits) / len(relevant)
    for k in CUTOFFS:
        hits = hits100 if k == 100 else relevant.intersection(ranked[:k])
        result[f"recall_at_{k}"] = len(hits) / len(relevant)
        if history is None:
            continue
        result[f"seen_recall_at_{k}"] = len(hits & seen) / len(seen) if seen else None
        result[f"unseen_recall_at_{k}"] = (
            len(hits & unseen) / len(unseen) if unseen else None
        )
        result[f"union_recall_at_{k}"] = len(hits | recent_hits) / len(relevant)
        result[f"incremental_recall_at_{k}"] = len(hits - recent_hits) / len(relevant)
    return result


def means(rows):
    """Average each metric over days with a defined value, including zero NDCG days."""
    result = {}
    for key in METRICS:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = fmean(values) if values else None
    return result


def rolling(rows, window=7):
    """Append trailing calendar-day means to consecutive daily results."""
    for i, row in enumerate(rows):
        avg = means(rows[max(0, i + 1 - window) : i + 1])
        row.update({f"rolling_{key}": value for key, value in avg.items()})
