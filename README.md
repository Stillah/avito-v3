I am building an item-to-item recommendation system for Avito, a classifieds marketplace. Help me develop, evaluate and improve recommendation models for this task.

## 1. Objective

Given a user and a seed (anchor) item, recommend a ranked list of relevant items that the user is likely to view during the next calendar day.

Evaluation metrics:
- Primary: NDCG@10
- Secondary: Recall@100

The ultimate goal is to maximize NDCG@10 while maintaining high candidate recall.

## 2. Dataset

The dataset is located in bootcamp_w1_2027/public_dataset/.
The official description is in bootcamp_w1_2027/public_dataset/README.md.

### catalog.parquet

Contains 18,702,097 unique listings.

Columns:
- item_id — listing identifier
- microcat_id — microcategory identifier
- location_id — location identifier
- region_id — region identifier

### history.parquet

Contains 103,244,454 interactions from 2,235,923 unique users over 28 days.

Columns:
- user_id
- item_id
- event_type
- event_time_offset_us
- microcat_id
- location_id
- region_id

Event types:
- view — viewing a listing (91.19%)
- favorite — adding a listing to favorites (7.08%)
- first_text_message — sending the first message to the seller regarding a listing (1.73%)

Timestamps are anonymized negative offsets in microseconds relative to dataset collection time, with actual second-level precision.

### requests.parquet

Contains 31,038 recommendation requests for automatic evaluation.

### requests_extra.parquet

Contains all 539,098 recommendation requests, including requests.parquet.

Both request files contain:
- request_id
- user_id
- anchor_item_id
- anchor_view_offset_us

Requests cover the final six hours of the interaction history.

## 3. Mandatory recommendation constraints

Every recommended item must:

- Be active, approximated by membership in catalog.parquet.
- Have exactly the same microcat_id as the anchor item.
- Differ from the anchor item.
- Be unique within the recommendation list.
- Have no first_text_message interaction from the requesting user before prediction time.

Previously viewed and favorited items are allowed and potentially valuable.

There is no seller_id in the dataset, so message exclusions can only be applied at the user-item level.

Do not impose a hard geographic restriction. Location and region should be considered ranking features.

## 4. Evaluation methodology

Use rolling temporal evaluation on history.parquet.

For each evaluation day:

1. Construct recommendation requests from the preceding day's final six hours, mirroring the actual request distribution.
2. Use one request per distinct user-anchor pair, taking the latest anchor view.
3. Use interactions available strictly before the beginning of the target day.
4. Predict up to 500 ranked candidates for retrieval diagnostics.
5. Define ground truth as ALL distinct eligible items viewed by the user during the next calendar day.
6. Apply the same eligibility constraints to predictions and ground truth.
7. Calculate binary-relevance NDCG@10 and Recall@100.
8. Give every request with empty ground truth zero NDCG@10. Report its count and keep recall conditional on having positives.
9. Average metrics across requests within each day, then across days with equal day weights.
10. Report daily metrics, seven-day rolling means and the overall mean.

Since actual calendar dates are unavailable, treat the collection timestamp as a day boundary.

Prevent temporal leakage in candidate generation, feature engineering, model training and evaluation. Training labels must precede evaluation days.

The next-day relevance definition is our offline evaluation assumption because official ground-truth labels are unavailable.

## 5. Important EDA findings

- 18,702,097 unique catalog items.
- 10,349,822 unique historical items.
- 7,710,935 items present in both catalog and history.
- 10,991,162 catalog items have no recorded interactions.
- 2,638,887 historical items are absent from the catalog.
- 59.06% of catalog items have no recorded views.
- 27 microcategories, 3,943 locations and 85 regions.
- 14.59% of scored anchors have no earlier views before the request window.
- 29.81% of scored anchors have fewer than five earlier views.
- 81.34% of unambiguous next-item transitions remain within the same microcategory.
- 36.14% remain within the same location.
- Approximately 63.5% of scored requests have later user activity in history, creating a potential leakage risk.

Negative IDs are valid. Treat identifiers as categorical values.

## 6. Existing experiments

A simple learned behavioral ranker has already demonstrated that the available features can substantially outperform basic collaborative filtering.

Results on five held-out days, with 5,000 sampled requests per day:

Model                         NDCG@10    Recall@100
Simple co-view CF             0.05788    0.09502
Recent views                  0.10473    0.11338
CF with personalized fill     0.06428    0.15812
Learned behavioral ranker     0.16433    0.19128

The behavioral ranker uses:
- Time since last user-item interaction
- Number of previous views
- Favorite status
- Number of distinct interaction days
- Co-view frequency
- Smoothed historical next-day relevance probabilities

Use these results as experimental benchmarks. Compare future models on identical temporal splits and request samples.

## 7. Technical constraints

My machine has approximately 8 GB of RAM. Solutions should also scale comfortably to 16 GB.

Preferred stack:
- Python
- Polars for data processing and feature engineering
- NumPy
- SciPy for sparse matrices
- CatBoost for learning to rank
- Parquet for intermediate storage

Prefer Polars over DuckDB and Pandas for future implementations.

The complete Polars EDA has already been tested successfully:
- Runtime: approximately 133 seconds
- Peak resident memory: 1.56 GiB
- Temporary disk usage: 1.89 GiB

Use memory-efficient techniques:
- Lazy evaluation and streaming
- Column projection and predicate filtering
- Int32 identifiers and Int64 timestamps
- Partitioning by user or item
- Batched candidate generation and ranking
- Bounded time-window joins
- Sparse representations
- Cached intermediate features

Avoid unrestricted interaction self-joins, dense user-item matrices and unnecessary full-dataset materialization.


## 8. Running the offline evaluation

Use a private Kaggle Python script with the project root on the import path.
Set `DATA` to the mounted `bootcamp_w1_2027/public_dataset` directory. Run
from `/kaggle/working` with the dependencies in [pyproject.toml](pyproject.toml).
Sampled runs use DuckDB 2.0.1 to reproduce the ordering by
`hash(user_id, anchor_item_id)` with signed Int32 IDs.

```sh
python -m pytest -q src/tests
python -m src.evaluate --data "$DATA" --model als
python -m src.evaluate --data "$DATA" --model recent --history-days 7
python -m src.evaluate --data "$DATA" --model bpr --history-days 7
```

Defaults are `--start-day -5 --end-day -1 --limit 5000`. Sampling precedes
label construction. Use `--limit 0` for all requests. The history window
defaults to seven days for ALS, BPR and external predictions, and one day for
recent views. Each fold requires a full window. For target day D, the last
training day is D−1, and the final six hours of that day supply the requests.
All first messages before D count for exclusions, including older messages.

The first run caches daily partitions and first-message times in
`.eval_cache`. Supply a fresh `--cache` path if the data changes. Each run
writes `daily.csv`, `summary.json` and `trend.svg` to `evaluation/<model>_7d/`
for seven days of history. Use `--output` to keep a separate experiment.

### Evaluate predictions from Polars or CSV

For a historical target day, build predictions for the same cutoffs and
request sample. This example sends the rankings directly to the evaluator.

```python
from pathlib import Path
from src.evaluate import DAY, benchmark, prepare, requests, views

cache = Path("/kaggle/working/.eval_cache")
prepare(Path(DATA), cache)
day = -1
seeds = requests(views(cache, day - 1), day * DAY, limit=5000)
# Your predictor returns user_id, anchor_item_id and an ordered item_ids list.
predictions = my_predictor(seeds)
metrics = benchmark(predictions, cache=cache, day=day, history_days=7)
```

Pass a Polars DataFrame or replace `predictions` with a CSV path. Accepted keys
are `user_id, anchor_item_id`, `request_id` (historical IDs have the form
`r_{user_id}_{anchor_item_id}`), or `user_id, catalog_cat` for shared lists.
Use `item_ids` or `ids` with ordered integer lists in Polars or space-separated
IDs in CSV. Include `day` for multiple days. The command below scores a
single-day CSV.

```sh
python -m src.evaluate --data "$DATA" --predictions predictions.csv --start-day -1 --end-day -1
```

An omitted request gets an empty list. Unknown requests, duplicate keys,
duplicate listings, out-of-category items and prior contacts are rejected.
The evaluator removes the anchor before taking the first 500 predictions.
Shared rankings can supply 501 items to compensate for anchor removal.
External rankings may include catalog listings without training views.
Final submission requests lack next-day labels and cannot be scored offline.

### Metrics

[Metrics](src/metrics.py) use binary relevance. NDCG@10 uses the ideal
ranking of up to ten positives. Recall@100 and Recall@500 use every distinct
eligible next-day view in the denominator, including items outside the
model's training inventory. The primary `ndcg_at_10` averages over every
sampled request, including those with no eligible labels. The separate
`ndcg_at_10_nonempty` and recall metrics use only requests with eligible
labels. In the reports, `requests` is the primary NDCG denominator and
`scored` counts requests with at least one eligible positive.
The report averages requests within each day, then days equally. Rolling
means cover up to seven consecutive calendar days.

Historical reports without `ndcg_empty_targets` used the conditional
definition of NDCG. For those runs, multiply each day's NDCG by
`scored / requests` before averaging over days to compare with the
current primary metric. A day with requests and no positives contributes
zero.

- Seen and unseen recall split positives by whether the buyer viewed the
  listing in the selected history window. Ranks stay fixed. A request only
  contributes to segments where it has positives.
- Union recall uses the set union of the model's top K and the 100 most recent
  eligible distinct views. Its candidate budget can reach K + 100.
  Incremental recall is the absolute gain over recent views alone.
- Training time covers interaction preparation for the model and fitting.
  Inference covers factor scoring, contact filtering and top-K selection.
  External files have no model timings. Total time also includes cache
  preparation, validation and evaluation.

### All-request NDCG and candidate generation

The [independent filter audit](src/scripts/filter_audit.py) reconstructs
the last six hours of seed views for each day from the raw files with
DuckDB. It checks the exact sample and anchor timestamps, previous
messages across all earlier days, catalog categories, and per-anchor
next-day labels against the cached Polars evaluation. It also checks
the saved 100-item lists and computes binary NDCG separately.

The [Kaggle audit](https://www.kaggle.com/code/st1ller/avito-v3-zero-ndcg-audit)
matched all 25,000 requests and both label counts and scores on each of
days -5 through -1. The [frozen PPR/DCNv2 baseline](src/evaluation/filters/baseline/summary.json)
had 15,631 nonempty and 9,369 empty requests. It scored 0.11276 over all
requests and 0.18039 over nonempty requests. Previously viewed items
contributed 0.09963 to the primary NDCG and unseen items contributed
0.01312. [Perfect-order diagnostics](src/evaluation/filters/audit.json)
use labels only to compute upper bounds. The existing 100 candidates
would reach 0.30633 if all relevant items in the list were ranked first.

The [new generator](src/candgen/learned.py) learns to combine the previous
five sources with [two buyer-neighbor variants and local trends](src/candgen/temporal.py)
and [earlier views and favorites](src/candgen/intent.py). Neighborhoods
use up to 160 other buyers with similar recent histories. Listings get
votes with either a 72-hour or a 12-hour half-life. Local trends weight
recently active listings by the buyer's location and region preferences.
The revisit source extends back to day -28. The other sources use the
preceding seven days. All sources exclude prior contacts.

[Feature preparation](src/candgen/retrieval_data.py) keeps 81 signals,
including source ranks, popularity changes, time until the next observed
action, and repeat activity. It retains all positive candidates and high
ranks for training and samples one eighth of remaining negatives with
inverse probability weights. Empty training lists carry no preference
information. Evaluation keeps the entire deduplicated candidate union
and includes all sampled requests in NDCG.

The two DCNv2 outputs estimate per-hit contributions to recall and
discounted gain before position weighting. A
[development run](src/evaluation/mixture_dev/retrieval/summary.json)
trained on days -16 through -11 and evaluated on -8 through -6.
The [held-out run](https://www.kaggle.com/code/st1ller/avito-v3-mixture-test)
trained on 6,568,346 sampled rows from days -16 through -6 for five
epochs on CUDA with seed 42. It used the original five evaluation days
and saved the [retrieval checkpoint](src/evaluation/mixture/mixture.pt).

| Model | All-request NDCG@10 | Recall@100 | Seen@100 | Unseen@100 |
| --- | ---: | ---: | ---: | ---: |
| [Frozen DCNv2 with PPR](src/evaluation/filters/baseline/daily.csv) | 0.11276 | 0.26689 | 0.87850 | 0.13846 |
| [Time-decayed neighbors](src/evaluation/mixture/neighbor/daily.csv) | 0.06728 | 0.21154 | 0.54790 | 0.13808 |
| [Learned retrieval](src/evaluation/mixture/retrieval/daily.csv) | 0.11530 | 0.29585 | 0.84462 | 0.17631 |
| [Same top 100 ordered by the gain output](src/evaluation/mixture/ordered/daily.csv) | 0.11490 | 0.29585 | 0.84462 | 0.17631 |

The retrieval output improved NDCG and Recall@100 on all five days.
Unseen recall improved while seen recall fell. The gain output preserved
membership and slightly reduced mean NDCG. These are offline results.
The original Stepik submission and its checkpoint remain unchanged.

The [development diagnostic](src/evaluation/mixture_dev/discovery.json)
breaks down the results for days -8 through -6. Of 182,410 eligible
next-day views counted once per request and listing, 34,753 concerned
listings with no earlier event anywhere in the observed history. On
these days the model scored 0.10736. Using the labels to sort just the
first ten would give 0.15033. Choosing the ten best from the first
100 with perfect knowledge would give 0.31383. These bounds measure
opportunity, and do not represent model scores. Within each segment the
denominator remains the ideal DCG of the whole request. Segment bounds
cannot be added because they compete for the same ten slots.

### Weighted implicit ALS (iALS)

[ALS](src/candgen/als.py) fits independent implicit-feedback models per microcategory.
Views, favorites and first messages have weights 1, 5 and 10. Each event's
weight decays exponentially with a two-day half-life. For an observed pair,
confidence is one plus ten times the sum of decayed weights. Unobserved pairs
have confidence one and zero preference. Previously viewed items stay eligible.

Defaults are `--factors 64 --epochs 15 --regularization 0.05 --alpha 10
--half-life-days 2 --seed 42`. ALS and BPR use the same batched exact
dot-product retrieval and break score ties by ascending signed item ID.

The CPU implementation uses `implicit.cpu.als`. On a Kaggle T4, use
`--device cuda` for the [PyTorch solver](src/candgen/als.py). The
`implicit` 0.7.3 CUDA 13 wheel omits the T4 architecture in its
[build configuration](https://github.com/benfred/implicit/blob/v0.7.3/implicit/gpu/CMakeLists.txt#L54-L69).
The PyTorch solver alternates buyer and listing updates on the GPU with
three warm-started conjugate gradient steps per update. It uses the same
confidence matrix, regularization and initialization as the CPU baseline.
For fixed listing factors Y, the system for buyer u is

```text
(YᵀY + λI + Σᵢ (cᵤᵢ − 1) yᵢ yᵢᵀ) xᵤ = Σᵢ cᵤᵢ yᵢ
```

Both sums run over observed listings. Sparse products compute only the
observed corrections. Grouping, exact retrieval and filtering run on CPU.
Each category gets its own NumPy generator seeded with the experiment seed
and the category's unsigned 32-bit ID. Floating-point reductions can still
differ between devices. [Tests](src/tests/test_evaluation.py) compare a
small update with a direct solve and check reproducibility on each device.

For a private Kaggle script, run from `/kaggle/working` with the source
on the Python path and the public dataset directory in `$DATA`.

```sh
python -m src.evaluate --data "$DATA" --model als --device cuda --seed 42 --factors 64 --candidate-dir evaluation/als_7d_cuda_64/candidates
python -m src.evaluate --data "$DATA" --model als --device cuda --seed 42 --factors 256 --candidate-dir evaluation/als_7d_cuda_256/candidates
python -m src.evaluate --data "$DATA" --model als --device cuda --seed 42 --factors 512 --candidate-dir evaluation/als_7d_cuda_512/candidates
```

The optional candidate directory stores per-day ranked IDs and scores for
reranking. To generate additional training days, pass the same device,
factor count and seed to `python -m src.ranking.candidates`.

### Kaggle retrieval results

Seven history days, targets -5 through -1, 5,000 requests per target day.
Of 25,000 requests, 15,631 had eligible positives. The original recent-views
NDCG@10 and Recall@100 matched the Kaggle results on each day.

| Model | NDCG@10 | Recall@100 | Recall@500 | Seen@100 | Unseen@100 | Seen@500 | Unseen@500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Recent views](src/evaluation/recent_7d_kaggle/summary.json) | 0.11078 | 0.15163 | 0.16341 | 0.89662 | 0 | 0.99294 | 0 |
| [Weighted ALS](src/evaluation/als_7d/summary.json) | 0.06081 | 0.18564 | 0.31746 | 0.47832 | 0.11877 | 0.72077 | 0.23255 |

The union of recent top 100 with ALS top 100 reached 0.25585 recall
(up to 200 candidates). With ALS top 500 it reached 0.35539 (up to 600).
These gains of 0.10422 and 0.20376 measure candidate coverage before reranking.
The [ALS run](https://www.kaggle.com/code/st1ller/avito-v3-als) spent
1,907.56 seconds training and 40.14 seconds retrieving across the five folds.
See the [daily scores](src/evaluation/als_7d/daily.csv) and
[trend plot](src/evaluation/als_7d/trend.svg).

### GPU iALS results

The private Kaggle runs use a single Tesla T4, 15 epochs, seed 42 and
the original seven-day folds. All runs have the same daily request and
positive counts. Training time includes matrix preparation and returning
factors to CPU. Each GPU run also saves the scored candidate Parquet
files in its output directory on Kaggle.

| Run | NDCG@10 | Recall@100 | Recall@500 | Unseen@100 | Unseen@500 | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU 64](src/evaluation/als_7d/summary.json) | 0.06081 | 0.18564 | 0.31746 | 0.11877 | 0.23255 | 1,907.56 |
| [T4 64](src/evaluation/als_7d_cuda_64/summary.json) | 0.06080 | 0.18557 | 0.31744 | 0.11865 | 0.23253 | 233.72 |
| [T4 256](src/evaluation/als_7d_cuda_256/summary.json) | 0.08969 | 0.23815 | 0.37382 | 0.13419 | 0.26283 | 528.50 |
| [T4 512](src/evaluation/als_7d_cuda_512/summary.json) | 0.09592 | 0.24862 | 0.37554 | 0.12925 | 0.25736 | 1,224.65 |

The [64-factor GPU control](https://www.kaggle.com/code/st1ller/avito-v3-ials-64-gpu)
trained 8.16 times as fast as the CPU run. Its mean NDCG@10, Recall@100
and Recall@500 differed by less than 0.0001 each. The
[256-factor model](https://www.kaggle.com/code/st1ller/avito-v3-ials-256-gpu)
improved those metrics on all five days. Recall@500 for previously viewed
listings went from 0.72075 to 0.92407. Unseen Recall@500 also rose from
0.23253 to 0.26283.

The [512-factor model](https://www.kaggle.com/code/st1ller/avito-v3-ials-512-gpu)
had the best standalone NDCG@10 and Recall@100 on each day. At 500
candidates, increasing the factor count from 256 to 512 added 0.00172
mean recall and reduced unseen recall on every day. Combining recent top
100 with iALS top 500 gave 0.38313 recall for 256 factors and 0.37887
for 512. These unions contain up to 600 listings. The 256-factor run is
the stronger choice to test alongside recent views. The reranking
experiments below used the original 64-factor CPU candidates.

### DCNv2 with four candidate sources

The four-source ranking pipeline uses [DCNv2](src/ranking/ranker.py) with a
listwise softmax objective. Use private Kaggle Python scripts with
`/kaggle/working` as the working directory. The original ranker comparisons
below are historical benchmarks. The current training code uses only DCNv2.

- Days -28 through -6 provide training data. Day -28 supplies the first
  history and requests, so the 22 next-day training targets run from -27
  through -6. For target day D, each source and feature uses the preceding
  seven days or all available earlier days if fewer than seven exist.
  The ranker stays fixed for days -5 through -1. Candidate sources refresh
  each day with events strictly before that day's cutoff, including earlier
  evaluation days. All earlier first messages count for exclusions.
- **iALS** fits 256 factors per microcategory on CUDA with 15 epochs and
  seed 42. It provides the top 500 and the exact dot product for every
  additional candidate.
- **Recent views** returns the 100 most recently viewed eligible distinct
  listings for the buyer and microcategory.
- **[Session-KNN](src/candgen/session.py)** splits views by buyer and
  microcategory at gaps over 30 minutes and every 32 events. Repeated items
  within each segment collapse to the last occurrence. The last ten distinct
  eligible views define the query. Each contributes up to 400 recent sessions
  from other buyers. The overlap score decays by a factor of 0.8 per query
  position and halves every two days with the age of the match. Dividing
  by the square root of session size discounts long sessions. Items in the
  100 closest sessions receive their sessions' similarity as votes.
- **Co-visitation** uses those same matching sessions before the nearest
  100 cutoff. Each context item votes for different items in the matching
  session. Votes halve every ten minutes of separation. Items viewed
  before the match receive a factor of 0.65.
- The two session sources each return up to 100 recommendations. A spare
  item per source allows anchor removal before truncation. A short or
  empty list stays short or empty in the standalone evaluation.
  Reciprocal rank fusion uses equal weights and a constant of 60.
- The [feature pipeline](src/ranking/features.py) deduplicates the four
  lists for each request. Added features are the log of one plus each
  session score and its reciprocal rank weight. The other 30 features
  include the raw ALS score, buyer history, co-views, geography and
  listing activity. Lists without positive labels give no training
  gradient. Evaluation includes every request with an eligible positive.
- DCNv2 scores the entire union of up to 800 listings, then returns 500.
  For comparison the same scores also rank the previous hybrid pool of up
  to 100 recent views filled to 500 from iALS. This comparison isolates
  candidate membership with the same model and features.

Set `DATA` to the public data directory and `CACHE` to the prepared cache.
In a Python script kernel the following commands can be run with
`subprocess.run` and the equivalent argument lists.

```sh
python -m src.ranking.candidates --cache "$CACHE" --multi-source --device cuda --factors 256 --seed 42 --days $(seq -27 -1)
python -m src.ranking.scikit-rank --data "$DATA" --cache "$CACHE" --candidates candidates --device cuda
```

The candidate step can run in disjoint day ranges. When using multiple
kernels, point `--candidates` at the directory containing their outputs.
For a separate feature stage, pass `--prepare-days` with each kernel's days
and `--output prepared` to the second command. Then run
`python -m src.ranking.scikit-rank --prepared /kaggle/input --device cuda`
with those feature outputs mounted. Include each day exactly once.
The ranker writes the checkpoint, settings, ranked Parquet files and
per-source metrics to `evaluation/session_dcn/`. Preparation and retrieval
run times are separate from DCNv2 training and inference.

### Session candidate results

The [private GPU run](https://www.kaggle.com/code/st1ller/avito-v3-session-dcn)
trained DCNv2 on 29,900,309 rows from 51,901 training requests with hits.
All 22 training targets contributed examples. Six epochs with seed 42 on a
Tesla T4 took 1,015.18 seconds. The [experiment record](src/evaluation/session_dcn/experiment.json)
contains the dates, history lengths, feature names and per-day sample counts.
The [fitted ranker](src/evaluation/session_dcn/ranker.pkl) uses 34 features.

Five evaluation days contributed 15,631 scored requests out of 25,000.
The averages give each day equal weight. Seen and unseen recall exclude
requests without positives in the corresponding segment.

| Source or ranking | NDCG@10 | Recall@100 | Seen@100 | Unseen@100 |
| --- | ---: | ---: | ---: | ---: |
| [iALS 256](src/evaluation/session_dcn/als/summary.json) | 0.08971 | 0.23817 | 0.72670 | 0.13422 |
| [Recent views](src/evaluation/session_dcn/recent/summary.json) | 0.11078 | 0.15163 | 0.89662 | 0 |
| [Session-KNN](src/evaluation/session_dcn/session_knn/summary.json) | 0.08844 | 0.13829 | 0.36409 | 0.08225 |
| [Co-visitation](src/evaluation/session_dcn/covisitation/summary.json) | 0.04520 | 0.12026 | 0.19401 | 0.09974 |
| [Reciprocal rank fusion](src/evaluation/session_dcn/fusion/summary.json) | 0.10774 | 0.23751 | 0.80657 | 0.11485 |
| [DCNv2 on the hybrid 500](src/evaluation/session_dcn/hybrid/summary.json) | 0.17851 | 0.27809 | 0.85541 | 0.15481 |
| [DCNv2 on all four sources](src/evaluation/session_dcn/combined/summary.json) | 0.17856 | 0.28021 | 0.85173 | 0.15775 |

With the same learned scores, expanding the pool to 575.09 candidates on
average improved Recall@100 on each day. Recall@500 rose from 0.38213 to
0.39535. The mean NDCG@10 difference was +0.00005 and varied in sign
across days. Both rankings use the new session features. The earlier
four-day ranker below also differed in training data and feature set.

### Personalized PageRank

[PageRank](src/candgen/ppr.py) builds a separate sparse buyer–listing graph
for each microcategory from the seven days before each target day. It uses
the same event weights as iALS. A view contributes 1, a favorite 5 and a
first message 10. Contributions halve every two days and sum by buyer and
listing. All past contacts remain ineligible for the buyer who sent them.

Each request starts with 35% of its mass on the anchor and 65% distributed
over the buyer's interactions in that category in proportion to their
weights. A step follows weighted edges from listings to buyers and back to
listings. At each step, 35% of the mass restarts at the initial distribution.
The implementation applies 20 iterations in batches of 64 requests with
two sparse matrix multiplications per iteration. It uses no random sampling.

The raw ranking uses the resulting listing probabilities. The adjusted
ranking divides each probability by the square root of one plus the
listing's total edge weight to discount popularity. Both exclude the
anchor and previously contacted items before taking the top 500. Items
with zero probability never fill short lists.

Run the [benchmark](src/scripts/ppr.py) from `/kaggle/working` in a private
Python script kernel. Set `CACHE` to the prepared day partitions' parent
and `DCN` to the directory containing the saved `combined_day*.parquet`
files. Omit `--baseline` for a standalone run.

```sh
python -m src.scripts.ppr --cache "$CACHE" --device cuda --baseline "$DCN"
```

The run writes ranked IDs and scores for each request, daily metrics,
summaries and plots to `evaluation/ppr/`. Both variants share the same
graph and walk. Each summary gives the elapsed time for the joint run.

The [private T4 run](https://www.kaggle.com/code/st1ller/avito-v3-personalized-pagerank)
took 350.98 seconds including evaluation. The [tests](src/tests/test_ppr.py)
compare CPU and CUDA results with a direct linear solve on a small graph.
Across days -5 through -1, 15,631 of 25,000 requests had eligible positives.
Each day contributes equally to the means.

| Model | NDCG@10 | Recall@100 | Recall@500 | Seen@100 | Unseen@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Raw PageRank](src/evaluation/ppr/raw/summary.json) | 0.16318 | 0.24944 | 0.38210 | 0.90180 | 0.11326 |
| [Popularity-adjusted PageRank](src/evaluation/ppr/adjusted/summary.json) | 0.14913 | 0.23396 | 0.37416 | 0.88816 | 0.09777 |
| [iALS 256](src/evaluation/session_dcn/als/summary.json) | 0.08971 | 0.23817 | 0.37383 | 0.72670 | 0.13422 |
| [DCNv2 on all four sources](src/evaluation/session_dcn/combined/summary.json) | 0.17856 | 0.28021 | 0.39535 | 0.85173 | 0.15775 |

[Raw PageRank](src/evaluation/ppr/raw/daily.csv) beat iALS 256 on NDCG@10
and both recall cutoffs on every day. It recovered more previously viewed
items. iALS had higher unseen Recall@100 on all five days.

The [fixed-size comparison](src/evaluation/ppr/comparison.csv) kept the
first 80% of the saved DCNv2 list, then filled the remaining places with
distinct PageRank candidates in order, falling back to DCNv2 if needed.
With raw PageRank, Recall@500 improved on all five days, from 0.39535 to
0.40605 on average. Recall@100 slipped from 0.28021 to 0.27909. Taking
the full union of both top 500 lists reached 0.43383 recall with 741.68
distinct items on average. The comparison leaves the first ten DCNv2
results unchanged. The following experiment retrains DCNv2 on a fixed
100-item mix.

### DCNv2 on 100 candidates with PageRank features

The [selection script](src/ranking/blend.py) compares 123 retrieval
policies on days -10 through -6. It averages Recall@100 across eligible
requests within each day and gives all five days equal weight. It freezes
the highest-scoring policy before evaluation on days -5 through -1.
Days -10 through -6 also participate in the final ranker fit. They serve
as development data and their metrics are reported separately.

- Inputs are the first 500 iALS and raw PageRank results and the first
  100 recent, Session-KNN and co-visitation results after anchor removal.
  PageRank varies by anchor. The other sources share lists within each
  buyer and microcategory.
- The search includes individual sources, priority slots filled from a
  second source, and weighted reciprocal rank fusion. For fusion, each
  source contributes its weight times `c / (c + rank)` when the listing
  is present. Reserved items come first in their source order. Ties break
  by ascending signed listing ID. Each distinct listing uses one slot.
- DCNv2 uses the previous 34 inputs plus `log1p(10000 * ppr_probability)`,
  `60 / (60 + ppr_rank)` and a missing iALS score indicator. PageRank
  features are zero outside its top 500. The earlier iALS files lack dot
  products for some additional PageRank items. Those scores use zero with
  the indicator set. A matched control drops just the two PageRank inputs.
- The same frozen policy supplies training and evaluation candidates.
  The ranker trains on targets -27 through -6 with at most seven preceding
  history days starting at -28. The evaluation checks that reranking
  preserves the exact candidate set for every request. At this depth
  Recall@100 measures retrieval and NDCG@10 measures ordering quality.

The [selection run](https://www.kaggle.com/code/st1ller/avito-v3-blend-select)
chose [a mix](src/evaluation/ppr_dcn/selection.json) with up to 10
recent views first. The remaining places use reciprocal rank fusion
with `c = 60`. iALS and PageRank each get weight 1. Session-KNN and
co-visitation each get 0.125. See the [full search](src/evaluation/ppr_dcn/selection_summary.csv)
and [daily scores](src/evaluation/ppr_dcn/selection_daily.csv).

| Candidate mix | Development Recall@100 |
| --- | ---: |
| iALS 256 | 0.24330 |
| Raw PageRank | 0.25361 |
| 20 recent views, then iALS | 0.25747 |
| Five sources with equal fusion weights | 0.25614 |
| Weighted fusion with 20 recent views | 0.27020 |
| Weighted fusion with 10 recent views | 0.27024 |

The top two policies were separated by only 0.00004. The experiment
uses the higher measured mean without assuming the exact quota will
generalize.

#### Held-out results

The [PageRank run](https://www.kaggle.com/code/st1ller/avito-v3-ppr-dcn)
and [control](https://www.kaggle.com/code/st1ller/avito-v3-ppr-dcn-control)
used the same 4,587,000 training rows from 45,870 requests with at least
one positive in their top 100. Both used six epochs, seed 42 and a Tesla
T4. Training took 294.89 and 283.34 seconds respectively. The 37-input
[ranker](src/evaluation/ppr_dcn/ranker.pkl) and
[weights](src/evaluation/ppr_dcn/weights.pt) are saved alongside the
[experiment settings](src/evaluation/ppr_dcn/experiment.json).

On days -5 through -1, all 25,000 sampled requests received 100 distinct
eligible items each. Of these requests, 15,631 had eligible next-day
views. PageRank covered 2,428,513 of the 2,500,000 candidates in its
top 500. The missing iALS score flag was set on 53,566 rows (2.14%).

| Stage | NDCG@10 | Recall@100 | Unseen Recall@100 |
| --- | ---: | ---: | ---: |
| [Selected 100 before reranking](src/evaluation/ppr_dcn/retrieval/summary.json) | 0.11640 | 0.26689 | 0.13846 |
| [DCNv2 without PageRank features](src/evaluation/ppr_dcn_control/reranked/summary.json) | 0.17927 | 0.26689 | 0.13846 |
| [DCNv2 with PageRank features](src/evaluation/ppr_dcn/reranked/summary.json) | 0.18039 | 0.26689 | 0.13846 |
| [Previous DCNv2 on the larger four-source pool](src/evaluation/session_dcn/combined/summary.json) | 0.17856 | 0.28021 | 0.15775 |

The two PageRank inputs improved mean NDCG@10 by 0.00113 relative to
the matched control. The difference was positive on four of five
[days](src/evaluation/ppr_dcn/reranked/daily.csv). The previous ranker
scored 575 candidates per request on average. The new run improved
NDCG@10 on all five days while losing 0.01332 mean Recall@100 against
that larger pool. Both new models preserve all 100 input candidates,
so their Recall@100 is fixed by retrieval.

To reproduce the run, use private Kaggle Python scripts in
`/kaggle/working`. Mount the prepared cache, the four-source candidate
outputs and [raw PPR folds](src/ranking/ppr_candidates.py). Each filename
must appear only once under `CANDIDATES`. The first command generates the
raw PPR files if they are missing. The remaining commands use a frozen
selection and prepare features once for both models.

```sh
python -m src.ranking.ppr_candidates --cache "$CACHE" --device cuda --days $(seq -27 -1) --output ppr
python -m src.ranking.blend --cache "$CACHE" --candidates "$CANDIDATES" --output selection
python -m src.ranking.scikit-rank --cache "$CACHE" --data "$DATA" --candidates "$CANDIDATES" --selection selection/selection.json --prepare-days $(seq -27 -1) --output prepared
python -m src.ranking.scikit-rank --prepared prepared --device cuda --output evaluation/ppr_dcn
python -m src.ranking.scikit-rank --prepared prepared --device cuda --no-ppr-features --output evaluation/ppr_dcn_control
```

### Original GPU ranking results with 64-factor ALS

The [private Kaggle run](https://www.kaggle.com/code/st1ller/avito-v3-scikit-rank)
used scikit-rank 1.0.0 with listwise softmax, two cross layers, hidden layers
of 64 and 32 units, 30 numeric features and six epochs. It trained on 5,037,029
rows in 9,646 groups with hits. On the same five days as the retrieval
benchmark, 15,631 of 25,000 requests had eligible positives. All daily
baseline NDCG@10, Recall@100 and Recall@500 values matched the earlier run.

| Ranking | NDCG@10 | Recall@100 | Seen Recall@100 | Unseen Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| [Original ALS](src/evaluation/scikit_rank/als/daily.csv) | 0.06081 | 0.18564 | 0.47832 | 0.11877 |
| [DCN on ALS 100](src/evaluation/scikit_rank/als_100/daily.csv) | 0.14935 | 0.18564 | 0.47832 | 0.11877 |
| [DCN on ALS 500](src/evaluation/scikit_rank/als_500/daily.csv) | 0.16525 | 0.22996 | 0.68086 | 0.13288 |
| [DCN on hybrid 100](src/evaluation/scikit_rank/hybrid_100/daily.csv) | 0.17119 | 0.22427 | 0.72895 | 0.11230 |
| [DCN on hybrid 500](src/evaluation/scikit_rank/hybrid_500/daily.csv) | **0.17554** | **0.25736** | **0.88483** | 0.12442 |

Hybrid 500 had the highest NDCG@10 on every evaluation day. Compared with
ALS 500, reserving places for recent views increased seen recall and lowered
unseen recall. Use ALS 500 if discovery is the main objective. The 500-item
pools covered 0.31746 (ALS) and 0.35239 (hybrid) of eligible positives.

The [experiment record](src/evaluation/scikit_rank/experiment.json) records
a Tesla T4, CUDA training time of 92.16 s and 3.75 s for scoring the shared
candidate union. The full ranking job took 1,078.91 s excluding candidate
generation. The 100- and 500-item variants share those timings. The
[fitted model](src/evaluation/scikit_rank/ranker.pkl) and
[weights](src/evaluation/scikit_rank/weights.pt) are saved alongside the reports.
The per-request Parquet predictions remain in the private Kaggle run.
An [independent audit](src/evaluation/scikit_rank/audit.json) reloaded the
saved model and checked membership of all 100,000 ranked lists. Every pool
contained exactly 100 or 500 eligible distinct listings as configured.

### CatBoostRanker and DCNv2 with 256-factor iALS

The [paired Kaggle run](https://www.kaggle.com/code/st1ller/avito-v3-ials-rank-comparison)
used [training candidates](https://www.kaggle.com/code/st1ller/avito-v3-rank-als-train)
from days -9 through -6 and [evaluation candidates](https://www.kaggle.com/code/st1ller/avito-v3-rank-als-test)
from days -5 through -1. Each model trained on 4,997,464 rows in 9,878
queries with hits and was evaluated on 15,631 requests with eligible positives.
The evaluation pools included 127,924 recent additions outside their
request's ALS top 500. Both models received an exact ALS score for each
addition. Comparisons with the older 64-factor run also reflect a change
in candidate generation and cannot isolate the effect of the raw score.

| Candidate pool | DCNv2 NDCG@10 | CatBoost NDCG@10 | DCNv2 Recall@100 | CatBoost Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| ALS 100 | 0.17067 | 0.17102 | 0.23810 | 0.23810 |
| ALS 500 | 0.17556 | 0.17554 | 0.26770 | 0.26786 |
| Hybrid 100 | 0.17638 | 0.17636 | 0.25266 | 0.25266 |
| Hybrid 500 | 0.17736 | 0.17725 | 0.27352 | 0.27348 |

The [unranked iALS baseline](src/evaluation/rank_comparison/dcn/als/summary.json)
scored 0.08971 NDCG@10 and 0.23810 Recall@100 in this run. For hybrid
500, [DCNv2](src/evaluation/rank_comparison/dcn/hybrid_500/daily.csv) led
on mean NDCG@10 by 0.00011, while [CatBoost](src/evaluation/rank_comparison/catboost/hybrid_500/daily.csv)
led on three of five days. Both lists had Recall@500 of 0.38211. DCNv2
had higher unseen Recall@100 (0.15030 vs 0.14521), while CatBoost had
higher seen Recall@100 (0.88328 vs 0.84730).

The [paired audit](https://www.kaggle.com/code/st1ller/avito-v3-rank-paired-audit)
verified matching candidate sets for all 25,000 requests across all four
pools. For hybrid 500, it resampled 13,547 buyers 5,000 times, keeping each
buyer's requests together and weighting each evaluation day equally.
The [95% bootstrap intervals](src/evaluation/rank_comparison/audit.json)
for DCNv2 minus CatBoost were −0.00114 to +0.00130 for NDCG@10 and
−0.00125 to +0.00133 for Recall@100. Both include zero. These estimates
cover buyer sampling for the two fitted models on these five days.

On a Tesla T4, [DCNv2](src/evaluation/rank_comparison/dcn/experiment.json)
trained in 92.00 seconds and [CatBoost](src/evaluation/rank_comparison/catboost/experiment.json)
in 116.04 seconds. The [CatBoost feature report](src/evaluation/rank_comparison/catboost/feature_importance.csv)
measures changes in predictions. It does not measure the NDCG gain from
adding a feature.

### PinnerFormer retrieval

The [PinnerFormer model](src/candgen/pinnerformer.py) adapts
[Pinterest's dense all-action approach](https://arxiv.org/abs/2205.04507)
to next-day listing views. Each query represents one buyer and microcategory.
All anchors in that group share the query. The evaluator removes the
individual anchor before truncating the results. Repeat views are eligible.

- **Listing pretraining** uses [Item2Vec](src/candgen/item2vec.py) on days
  -28 through -13. A sentence contains one buyer's views in a microcategory
  on one day. Consecutive repeats collapse. Skip-gram trains 64-dimensional
  vectors with a five-item context window and a minimum count of two.
  The ordered ID and vector arrays are frozen. Multithreaded pretraining can
  vary between runs. Reuse the same arrays to reproduce a checkpoint.
- **Transformer training** uses days -12 through -6, before the first evaluation
  day. The [sampler](src/candgen/pinner_data.py) selects up to eight positions
  from a window of up to 128 events per buyer and microcategory each epoch.
  Views, favorites and first messages enter the history. Each prefix predicts
  one sampled view strictly later and at most 24 hours ahead. Prefixes must
  have a complete future window. The current listing and listings contacted
  by that time cannot be positives. The sampler skips a position if eight
  draws fail. This rolling target differs from the calendar-day evaluation.
- **Model** uses three causal pre-norm Transformer blocks of width 128, four
  attention heads and a 64-dimensional normalized retrieval space. Inputs
  combine frozen item vectors with location, region, category, event type,
  time and gap features. Out-of-vocabulary items use a deterministic
  random code plus their metadata. The loss uses same-category in-batch
  and uniform negatives with a frequency-based sampling correction.
- **Evaluation** freezes all learned parameters. Each day uses the latest
  seven days of interactions. Exact cosine search scores every listing in
  the category with an interaction in that window. Prior contacts are
  masked before retrieval. Ground truth includes all eligible listings.
  Hybrid comparisons use previously saved scikit-rank predictions solely
  for measuring overlap. The union includes up to 2K items. The fixed-budget
  comparison keeps the first 80% from the hybrid ranking, fills remaining
  places from PinnerFormer and backfills any shortage from the hybrid pool.

Run these stages as private Kaggle scripts with the same prepared day cache.
The second script takes the first script's `item2vec` output directory and
uses CUDA. Point the optional `--hybrid` argument to the folder with the
five saved `hybrid_500_day*.parquet` files. Outputs go to
`evaluation/pinnerformer/` under the working directory.

```sh
python -m src.candgen.item2vec --cache "$CACHE" --output item2vec
python -m src.scripts.pinnerformer --data "$DATA" --cache "$CACHE" --vectors "$VECTORS" --hybrid "$HYBRID"
```

### PinnerFormer results

The [Kaggle run](https://www.kaggle.com/code/st1ller/avito-v3-pinnerformer)
used 21,513,671 training events and three epochs on a single Tesla T4.
Training took 248.66 s and retrieval including daily inventory preparation
took 41.97 s across five days. Separate [Item2Vec pretraining](https://www.kaggle.com/code/st1ller/avito-v3-item2vec)
took 926.46 s. The [checkpoint](src/evaluation/pinnerformer/pinnerformer.pt)
contains the model configuration and weights. Reuse the Item2Vec run's
`items.npy`, `vectors.npy` and `item2vec.json` and the versioned catalog when
loading the checkpoint.

| Candidate source | NDCG@10 | Recall@100 | Recall@500 |
| --- | ---: | ---: | ---: |
| [PinnerFormer](src/evaluation/pinnerformer/summary.json) | 0.01551 | 0.05607 | 0.12688 |
| [Weighted ALS](src/evaluation/als_7d/summary.json) | 0.06081 | 0.18564 | 0.31746 |
| [Hybrid 500 with DCNv2](src/evaluation/scikit_rank/hybrid_500/summary.json) | 0.17554 | 0.25736 | 0.35239 |

For [the same 15,631 scored requests](src/evaluation/pinnerformer/hybrid.csv),
keeping the first 400 hybrid candidates and filling the remaining 100 slots
from PinnerFormer lifted Recall@500 to 0.36278 on average, with gains on
each of the five days. At K=100, the corresponding 80/20 mix lowered
recall to 0.25015. The mixed lists keep the original leading results.
They measure coverage without retraining DCNv2. The full union of both
top-500 lists covered 0.39289 of positives at an average of 958 candidates.

The [coverage audit](src/evaluation/pinnerformer/audit.json) reloaded the
checkpoint and independently verified the mixed-pool result. Averaged by
request and then day, 41.44% of eligible positives had pretrained vectors.
Recall@500 on those positives was 0.21292 for PinnerFormer and 0.37255 for ALS.
For positives without pretrained vectors it was 0.04411 and 0.26672,
respectively. Each segment excludes requests with no positives in that
segment. The split describes item-vector availability, independent of
whether the buyer previously viewed the item.

### Shared 23-day training experiment

Both stages use days -28 through -6 inclusive. Run these commands in
separate private Kaggle Python scripts with `/kaggle/working` as the
working directory. Mount the first script's `item2vec` directory as
`$VECTORS` for the GPU script. Use the same cached days and hybrid lists
as in the original experiment.

```sh
python -m src.candgen.item2vec --cache "$CACHE" --start-day -28 --end-day-exclusive -5
python -m src.scripts.pinnerformer --data "$DATA" --cache "$CACHE" --vectors "$VECTORS" --hybrid "$HYBRID" --shared-start-day -28 --device cuda
```

The second command requires an exact match between the embedding dates
and the Transformer training dates. The embeddings stay frozen during
Transformer training. They can encode later interactions within the training
period, including some training targets. Neither model fits on days -5
through -1. The original commands retain the disjoint training periods.

Each buyer and microcategory can contribute several training windows per
epoch. Eligible prefix positions are grouped by calendar day and split
into chunks spanning at most 128 events. Each window ends at its last
eligible position and includes up to 128 events from that day and the six
preceding days. Context can overlap between windows. Each prefix belongs
to just one window, with up to eight selected per window per epoch.
The 24-hour target can cross midnight. Day -6 supplies targets only
because every prefix needs a complete future horizon before day -5.

Evaluation still uses seven rolling days of history, the same 5,000
requests per day and the same hybrid candidate lists. The new output
directory is `evaluation/pinnerformer_shared/`. Its checkpoint must be
paired with the new Item2Vec arrays. The comparison changes both training
periods and the sampler together, so it cannot isolate their individual effects.

The [Item2Vec run](https://www.kaggle.com/code/st1ller/avito-v3-shared-item2vec)
trained 3,950,054 vectors in 1,319.93 seconds on CPU. The
[PinnerFormer run](https://www.kaggle.com/code/st1ller/avito-v3-shared-pinnerformer)
used 58,871,529 events and roughly 23.44 million supervised positions per
epoch. Three epochs took 1,295.83 seconds on one Tesla T4. The
[checkpoint](src/evaluation/pinnerformer_shared/pinnerformer.pt) and
[report](src/evaluation/pinnerformer_shared/summary.json) are stored separately
from the original run.

| Candidate source | NDCG@10 | Recall@100 | Recall@500 |
| --- | ---: | ---: | ---: |
| Original PinnerFormer | 0.01551 | 0.05607 | 0.12688 |
| Shared 23-day PinnerFormer | 0.03160 | 0.09783 | 0.19718 |
| Weighted ALS | 0.06081 | 0.18564 | 0.31746 |

All three metrics improved over the original on [each evaluation day](src/evaluation/pinnerformer_shared/daily.csv)
across the same 15,631 scored requests. Pretrained vectors covered 61.04%
of eligible positives on average, up from 41.44%. Coverage declined from
74.89% on day -5 to 51.04% on day -1. Recall@500 fell from 0.24654 to
0.16911 over those days. Average Recall@500 was 0.29472 for positives with
vectors and 0.01003 for those without. The set of items in each segment
changes when the pretraining dates change.

The [fixed-size comparison](src/evaluation/pinnerformer_shared/hybrid.csv)
kept 400 hybrid candidates and filled 100 places from PinnerFormer.
Recall@500 reached 0.37279, up from 0.35239 for the hybrid alone and
0.36278 with the original PinnerFormer. The 80/20 mix at 100 candidates
gave 0.25583, slightly below the hybrid's 0.25736. These are coverage
measurements before any new ranker training.

## 9. BPR baseline

[BPR](src/candgen/bpr.py) fits independent buyer and listing factors in each microcategory.
It groups catalog views by category in batches, then deduplicates buyer–listing
pairs across the full training window. Repeated views on different days count
as a single positive. In every epoch, each
positive is paired with a uniformly sampled listing viewed by someone else
in the category and unseen by that buyer. Buyers who viewed the entire
training inventory have no negative pairs. The objective maximizes the log
sigmoid of the positive minus negative dot product with L2 regularization.

Defaults are `--factors 16 --epochs 8 --seed 42`, learning rate 0.15 and
regularization 0.01. Scoring uses batches of 64 buyers and preserves previously
viewed items. The anchor determines the category and the excluded listing.
Within a category, different anchors for one buyer share a ranking before
exclusion. This baseline uses no recency, geographic features or popularity
fallback.

All four runs used the same 25,000 sampled requests over days −5
through −1. Of these, 15,631 had eligible next-day views and 9,369 were
excluded. All runs used the existing cache. Runtime includes evaluation and
some overlap with other runs. Memory is peak Windows working set.

| Model | History | NDCG@10 | Recall@100 | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BPR](src/evaluation/bpr/summary.json) | 1 day | 0.01485 | 0.05734 | 286.2 | 590 |
| [BPR](src/evaluation/bpr_7d/summary.json) | 7 days | 0.01562 | 0.06380 | 935.7 | 1,027 |
| [Recent views](src/evaluation/recent/summary.json) | 1 day | 0.10473 | 0.11338 | 6.1 | 519 |
| [Recent views](src/evaluation/recent_7d/summary.json) | 7 days | 0.11078 | 0.15163 | 21.2 | 944 |

With 16 factors and eight epochs, seven days of BPR history improved average
Recall@100 by 11.3% and NDCG@10 by 5.2% relative to one day. Recall increased
on all five days. NDCG increased on two days, with the largest gain on day −3.
Recent views led on both metrics every day.

The [BPR implementation audit](src/evaluation/bpr_audit/README.md) checks the
gradient, negative sampler and ranking, and compares training duration and
factor count on a separate development day. With 64 factors BPR exceeded
recent views on Recall@100 on that day. Recent views still led on NDCG@10.

## 10. Submission requirements

Generate UTF-8 CSV files with the header:

request_id,item_ids

Each row must contain the request ID and up to 10 distinct item IDs separated by spaces, ordered by descending relevance.

Required files:
- answer.csv — predictions for requests.parquet, maximum size 5 MB, for Stepik.
- answer_extra.csv — predictions for requests_extra.parquet, for the GitHub repository.

Keep up to 500 candidates internally for recall diagnostics.

### Final DCNv2 fit for requests.parquet

[Candidate generation](src/ranking/final_candidates.py) uses the last
seven days of events for the five sources and all 28 days of contacts
for exclusions. [The submission script](src/ranking/submission.py)
keeps the selected 100-item mix and all 37 DCNv2 features, including
PageRank score and rank. It scores every row of `requests.parquet`.

The ranker uses all 27 next-day targets from -27 through -1. Day -28
supplies the first history. Training retains the established 5,000
historical requests per target day. It reuses the 22 prepared training
folds and constructs listwise labels from the five former evaluation
folds. Each training list needs at least one hit. Because the fit
includes those five days, their earlier metrics apply only to the
earlier checkpoint.

Run each stage in a private Kaggle Python script with working directory
`/kaggle/working`. Mount the prepared cache and public data for both
candidate jobs. For feature generation, also mount both candidate
outputs and the frozen `selection.json`. Run once for each `PART` in
0, 1 and 2. For the final GPU job mount all three feature outputs,
the five original prepared fold directories and the public data.

```sh
python -m src.ranking.final_candidates --data "$DATA" --cache "$CACHE" --source ppr --device cuda
python -m src.ranking.final_candidates --data "$DATA" --cache "$CACHE" --source collaborative --device cuda
python -m src.ranking.submission --data "$DATA" --cache "$CACHE" --part "$PART" --parts 3
python -m src.ranking.submission --data "$DATA"
```

The final job reloads the CSV and checks request order, ten distinct
recommendations per request, catalog membership, matching microcategory,
anchor and contact exclusions, and the 5 MB file size limit.

The [private final run](https://www.kaggle.com/code/st1ller/avito-v3-dcnv2-answer)
used 135,000 historical requests. Of these, 57,461 had at least one
candidate with a positive label. The former evaluation folds contributed
11,591 of these lists. Training on 5,746,100 rows for six epochs with
seed 42 took 491.91 seconds on a Tesla T4. The [training record](src/evaluation/ppr_full/training.json)
includes per-day counts and feature names. The [fitted ranker](src/evaluation/ppr_full/ranker.pkl)
and [weights](src/evaluation/ppr_full/weights.pt) are saved separately
from the evaluation checkpoint.

[answer.csv](answer.csv) contains 310,380 recommendations for all 31,038
official requests in their original order. It passed the
[submission checks](src/evaluation/ppr_full/submission.json) at 4,156,613
bytes. The downloaded file matches the SHA-256 hash computed on Kaggle.

**Reported Stepik NDCG@10 for this submission was 0.11315.**
The earlier [offline run](src/evaluation/ppr_dcn/reranked/daily.csv)
averaged 0.18039 over the five days after excluding 9,369 of 25,000
requests with no eligible next-day views. Counting those requests as
zero gives 0.11276. This comparison multiplies each day's NDCG@10 by
its scored request count, sums the five products and divides by 25,000.
The difference from Stepik is 0.00039. The two runs used different
requests and checkpoints, and Stepik's treatment of empty labels remains
unconfirmed.

## 11. Working approach

Act as an experienced recommendation systems engineer and machine learning researcher.

- Explain the reasoning behind modeling choices.
- Implement reproducible, modular and memory-efficient solutions.
- Run experiments on the actual dataset whenever possible.
- Measure NDCG@10, Recall@100, runtime and memory consumption.
- Validate eligibility constraints and temporal correctness.
- Compare improvements against existing baselines.
- Distinguish measured results from hypotheses.
- Avoid unnecessary complexity and prioritize measurable improvements.
- Preserve existing working solutions and submission files unless explicitly replacing them.

Our goal is to develop the strongest possible recommendation system using the available interaction history and anonymized categorical features within the hardware constraints.
