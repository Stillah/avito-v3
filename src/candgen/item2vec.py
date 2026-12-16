"""Pretrain frozen listing vectors on same-day, same-category browsing sequences."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from src.evaluate import GROUP, TIME, views


def sentences(frame):
    """Collapse consecutive repeats and keep one sentence per buyer/category/day."""
    return (frame.sort(*GROUP, TIME, "item_id")
            .filter(pl.col("item_id").ne_missing(pl.col("item_id").shift().over(GROUP)))
            .group_by(GROUP, maintain_order=True).agg(pl.col("item_id").cast(pl.String))
            .filter(pl.col("item_id").list.len() > 1)
            .select(pl.col("item_id").list.join(" ")).collect())


def pretrain(cache, output, start_day=-28, end_day=-12, workers=4, epochs=4, dim=64):
    from gensim.models import Word2Vec

    if not -28 <= start_day < end_day <= 0:
        raise ValueError("Expected -28 <= start_day < end_day <= 0 (exclusive end)")
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / "sessions.txt"
        with path.open("wb") as f:
            for day in range(start_day, end_day):
                sessions = sentences(views(cache, day))
                sessions.write_csv(f, include_header=False, quote_style="never")
                print(day, sessions.height, flush=True)
        model = Word2Vec(corpus_file=str(path), sg=1, window=5, min_count=2,
                         vector_size=dim, negative=5, epochs=epochs, workers=workers, seed=42)
    keys = np.asarray(model.wv.index_to_key, dtype=np.int32)
    order = np.argsort(keys)
    np.save(output / "items.npy", keys[order])
    # Sort and normalize in chunks to avoid duplicating the full float32 table.
    vectors = np.lib.format.open_memmap(output / "vectors.npy", mode="w+",
                                       dtype=np.float16, shape=(len(keys), dim))
    for i in range(0, len(keys), 100_000):
        x = model.wv.vectors[order[i:i + 100_000]]
        vectors[i:i + len(x)] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    vectors.flush()
    info = dict(start_day=start_day, end_day_exclusive=end_day, dim=dim, items=len(keys),
                epochs=epochs, workers=workers, sentences=model.corpus_count,
                seconds=round(perf_counter() - started, 2))
    (output / "item2vec.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("item2vec"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start-day", type=int, default=-28)
    parser.add_argument("--end-day-exclusive", type=int, default=-12,
                        help="First day excluded from pretraining")
    args = parser.parse_args()
    pretrain(args.cache, args.output, args.start_day, args.end_day_exclusive, workers=args.workers)
