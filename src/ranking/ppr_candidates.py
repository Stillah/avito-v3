"""Generate raw PageRank rankings for the rolling DCNv2 training folds."""

import argparse
from pathlib import Path

from src import evaluate as ev
from src.candgen.ppr import QUERY, recommend


def generate(cache, day, output, *, limit=5000, device="cuda"):
    if not -28 < day < 0:
        raise ValueError("Each target needs a prior history day")
    depth = min(7, day + 28)
    seeds, window, _, _, contacts = ev.fold_inputs(cache, day, limit, depth)
    timings = {}
    ranked = recommend(window, seeds, contacts, cutoff=day * ev.DAY, device=device,
                       timings=timings)[0]
    ev.validate(ranked.select(*QUERY, "ids"), window, contacts)
    if ranked.height != seeds.height or seeds.join(ranked, on=QUERY, how="anti").height:
        raise ValueError("Missing PageRank requests")
    output.mkdir(parents=True, exist_ok=True)
    ranked.write_parquet(output / f"raw_day{day}.parquet")
    print(day, depth, ranked.height, timings, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ppr"))
    parser.add_argument("--days", type=int, nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    for day in args.days:
        generate(args.cache, day, args.output, limit=args.limit, device=args.device)
