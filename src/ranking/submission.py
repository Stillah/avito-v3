"""Refit the selected PPR/DCNv2 model through day -1 and score requests.parquet."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl

from src import evaluate as ev
from src.ranking import blend
from src.ranking.features import PPR_FEATURES, QUERY, build_features, candidate_pool
from src.ranking.final_candidates import inputs, official_requests
from src.ranking.ranker import (
    CONFIG,
    fit_ranker,
    ranked_lists,
    score_pool,
    training_examples,
)

DAYS = tuple(range(-27, 0))
POLICY = "rrf60_ppr1_neighbors0.125_recent10"


def check_policy(selection):
    if (
        selection["policy"] != POLICY
        or selection["config"] != blend.policies()[POLICY]
        or selection["k"] != 100
        or tuple(selection["channels"]) != blend.CHANNELS
    ):
        raise ValueError("Expected the frozen top-100 PageRank policy")


def build_pool(seeds, batch, config, window=None, contacts=None):
    selected = blend.retrieve(seeds, batch, config)
    if window is not None:
        ev.validate(selected, window, contacts)
    if selected.filter(
        (pl.col("ids").list.len() != blend.K)
        | pl.col("ids").list.contains(pl.col("anchor_item_id"))
    ).height:
        raise ValueError("Unexpected candidate list")
    return candidate_pool(
        seeds, batch["als"], batch["recent"], batch, selected=selected, ppr=batch["ppr"]
    )


def prepare_official(data, cache, root, output, part, parts):
    """Keep the working set bounded by processing at most 5,000 requests at a time."""
    if not 0 <= part < parts:
        raise ValueError("Invalid feature partition")
    selection = json.loads(blend.single(root, "selection.json").read_text())
    check_policy(selection)
    requests, window, past, _, contacts = inputs(data, cache)
    requests = requests.select(*QUERY, "anchor_view_offset_us").sort(
        "user_id", "anchor_item_id"
    )
    start, end = (requests.height * i // parts for i in (part, part + 1))
    subset = requests.slice(start, end - start)
    frames = {}
    for name in blend.CHANNELS:
        keys = QUERY if name == "ppr" else ev.GROUP
        source = blend.single(root, f"official_{name}.parquet")
        frames[name] = (
            pl.scan_parquet(source)
            .join(subset.select(keys).lazy(), on=keys, how="semi")
            .collect(engine="streaming")
        )
    output.mkdir(exist_ok=True, parents=True)
    files = []
    for index, seeds in enumerate(subset.iter_slices(5000)):
        batch = {}
        for name, frame in frames.items():
            keys = QUERY if name == "ppr" else ev.GROUP
            batch[name] = frame.join(seeds.select(keys), on=keys, how="semi")
        pool = build_pool(seeds, batch, selection["config"], window, contacts)
        features = build_features(
            pool, seeds, window, past, data / "catalog.parquet", 0
        )
        if (
            features.height != blend.K * seeds.height
            or not features.select(
                pl.all_horizontal(pl.col(PPR_FEATURES).is_finite()).all()
            ).item()
        ):
            raise ValueError("Missing candidate or invalid feature")
        filename = f"official_features_{part}_{index}.parquet"
        features.write_parquet(output / filename)
        files.append(filename)
        print(filename, features.height, flush=True)
    info = {
        "part": part,
        "parts": parts,
        "files": files,
        "requests": subset.height,
        "selection": selection,
    }
    (output / f"official_part_{part}.json").write_text(json.dumps(info, indent=2))


def training_set(prepared, temp):
    """Reuse the original time-safe rows and convert the five former test folds into labels."""
    files, folds = [], []
    for day in DAYS:
        meta = blend.single(prepared, f"prepared_{day}.json")
        info = json.loads(meta.read_text())
        check_policy(info["selection"])
        if (
            info["day"] != day
            or info["history_days"] != min(7, day + 28)
            or info["seed"] != 42
            or info["factors"] != 256
            or info["first_test"] != -5
            or info["requests"] != info["limit"]
            or info["pool_rows"] != 100 * info["requests"]
        ):
            raise ValueError(f"Inconsistent historical fold on day {day}")
        if day < -5:
            path = meta.with_name(f"examples_{day}.parquet")
        else:
            features = pl.read_parquet(meta.with_name(f"features_{day}.parquet"))
            truth = pl.read_parquet(meta.with_name(f"truth_{day}.parquet"))
            examples = training_examples(features, truth, day, columns=PPR_FEATURES)
            path = temp / f"examples_{day}.parquet"
            examples.write_parquet(path)
            del features, examples, truth
        stats = (
            pl.scan_parquet(path)
            .group_by("qid")
            .agg(n=pl.len(), hits=pl.col("label").sum())
            .collect(engine="streaming")
        )
        if (
            stats.is_empty()
            or stats.filter(
                (pl.col("n") != 100)
                | (pl.col("hits") < 1)
                | (pl.col("qid") // 2**32 != -day)
            ).height
        ):
            raise ValueError(f"Invalid listwise examples on day {day}")
        folds.append(
            {
                "day": day,
                "history_days": info["history_days"],
                "requests": info["requests"],
                "training_groups": stats.height,
                "rows": stats["n"].sum(),
            }
        )
        files.append(path)
    return pl.scan_parquet(files).select(*PPR_FEATURES, "label", "qid"), folds


def train(prepared, output):
    import torch
    from accelerate.state import AcceleratorState

    start = perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("DCNv2 final training requires a GPU")
    with TemporaryDirectory(dir=output) as temp:
        rows, folds = training_set(prepared, Path(temp))
        model = fit_ranker(rows, epochs=6, device="cuda", columns=PPR_FEATURES)
    if AcceleratorState().device.type != "cuda":
        raise RuntimeError("DCNv2 did not train on CUDA")
    torch.save(model.model_.state_dict(), output / "weights.pt")
    model.save(output / "ranker.pkl")
    stats = {
        "model": "DCNv2 with PPR",
        "config": dict(CONFIG, epochs=6, features=PPR_FEATURES),
        "gpu": torch.cuda.get_device_name(0),
        "training_seconds": round(perf_counter() - start, 3),
        "policy": POLICY,
        "folds": folds,
        "historical_requests": sum(d["requests"] for d in folds),
        "training_rows": sum(d["rows"] for d in folds),
        "training_groups": sum(d["training_groups"] for d in folds),
    }
    (output / "training.json").write_text(json.dumps(stats, indent=2))
    print(
        "Training complete",
        stats["training_rows"],
        stats["training_seconds"],
        flush=True,
    )
    return model


def predict(model, prepared, requests):
    files = []
    first = json.loads(blend.single(prepared, "official_part_0.json").read_text())
    for i in range(first["parts"]):
        path = blend.single(prepared, f"official_part_{i}.json")
        info = json.loads(path.read_text())
        check_policy(info["selection"])
        if info["parts"] != first["parts"] or info["part"] != i:
            raise ValueError("Inconsistent official feature partition")
        files.extend(path.with_name(filename) for filename in info["files"])
    results = []
    for path in files:
        features = pl.read_parquet(path)
        ranked = ranked_lists(score_pool(model, features, columns=PPR_FEATURES))
        if ranked.filter(pl.col("ids").list.len() != blend.K).height:
            raise ValueError("Scored list has the wrong size")
        results.append(ranked.with_columns(pl.col("ids").list.head(10)))
    ranked = pl.concat(results)
    if (
        ranked.height != requests.height
        or ranked.join(requests, on=QUERY, how="anti").height
    ):
        raise ValueError("Features do not match the official request set")
    return requests.join(
        ranked, on=QUERY, how="left", validate="1:1", maintain_order="left"
    )


def write_answer(rows, data, output, *, extra=False, expected_sha256=None):
    """Validate the serialized file against the original requests, catalog and full history."""
    filename = "requests_extra.parquet" if extra else "requests.parquet"
    requests = official_requests(data, filename)
    csv_path = output / ("answer_extra.csv" if extra else "answer.csv")
    with TemporaryDirectory(dir=output) as tmp:
        staged = Path(tmp) / csv_path.name
        report = _validate_answer(rows, requests, data, staged, extra)
        if expected_sha256 and report["sha256"] != expected_sha256:
            raise ValueError(
                f"Original submission checksum mismatch: {report['sha256']}"
            )
        staged.replace(csv_path)
    name = "submission_extra.json" if extra else "submission.json"
    (output / name).write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    return report


def _validate_answer(rows, requests, data, csv_path, extra):
    if rows.height != requests.height:
        raise ValueError("Wrong number of requests")
    answer = rows.select(
        "request_id",
        item_ids=pl.col("ids").list.eval(pl.element().cast(pl.String)).list.join(" "),
    )
    answer.write_csv(csv_path)
    if not extra and csv_path.stat().st_size > 5_000_000:
        raise ValueError("answer.csv exceeds 5 MB")
    saved = pl.read_csv(csv_path, infer_schema=False)
    if saved.columns != ["request_id", "item_ids"] or not saved["request_id"].equals(
        requests["request_id"].cast(pl.String)
    ):
        raise ValueError("The CSV request IDs or order differ from the request file")
    ranked = requests.select(QUERY).with_columns(
        ids=saved["item_ids"].str.split(" ").cast(pl.List(pl.Int32))
    )
    if (
        not ranked["ids"].equals(rows["ids"])
        or ranked["ids"].null_count()
        or ranked.filter(
            (pl.col("ids").list.len() != 10)
            | pl.col("ids").list.contains(pl.col("anchor_item_id"))
        ).height
    ):
        raise ValueError("Expected ten ordered non-anchor recommendations per request")
    contacts = (
        pl.scan_parquet(data / "history.parquet")
        .filter(pl.col("event_type") == "first_text_message", pl.col(ev.TIME) < 0)
        .select(ev.PAIR)
        .unique()
        .collect(engine="streaming")
    )
    catalog = pl.scan_parquet(data / "catalog.parquet").select(
        "item_id", catalog_cat="microcat_id"
    )
    ev.validate(ranked, catalog, contacts)
    report = {
        "requests": ranked.height,
        "items_per_request": 10,
        "candidate_count": blend.K,
        "bytes": csv_path.stat().st_size,
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "checks": [
            "request IDs and order",
            "ordered top 10",
            "unique IDs",
            "catalog membership",
            "same microcategory",
            "no anchor",
            "all historical first messages",
        ],
    }
    if not extra:
        report["checks"].append("size")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--part", type=int)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.part is not None:
        prepare_official(
            args.data, args.cache, args.inputs, args.output, args.part, args.parts
        )
    else:
        model = train(args.inputs, args.output)
        predictions = predict(model, args.inputs, official_requests(args.data))
        write_answer(predictions, args.data, args.output)


if __name__ == "__main__":
    main()
