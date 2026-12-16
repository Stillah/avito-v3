# BPR implementation audit

## Implementation checks

Run `python -m unittest discover -s tests -v` in the project environment.
The [tests](../../tests/test_evaluation.py) compare one minibatch with finite
differences of the regularized objective, including repeated buyer and item
indices. They also compare the sampler with explicit per-buyer sets of unseen
items and the partial top-k algorithm with a full sort including score ties.

## Replay of target day −1

The audit used the original 5,000 sampled requests and 3,192 scored requests.
It reused the original data split, labels and factor trainer. It independently
looked up buyers, sorted the entire candidate list, removed exclusions and
calculated DCG, ideal DCG and recall from the hit positions. Both trained
scores matched the [saved day −1 row](../bpr/daily.csv).

| 16 factors, seed 42 | Viewed item wins | Pairwise loss | NDCG@10 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| Initial factors | 50.00% | 0.69519 | 0.00024 | 0.00165 |
| 8 epochs | 98.73% | 0.24048 | 0.01444 | 0.05451 |

The first two measures use the 2,902,698 distinct training views on day −2.
For each buyer and viewed item, the audit drew one uniform unseen item in the
same category by rejection sampling with a separate random generator. Both
models faced the same pairs. Loss is mean negative log sigmoid of the score
difference, excluding the regularization term. These are in-sample diagnostics.
The last two measures use next-day views.

The average scored request had about 78,393 eligible training items. A high
win rate against one random alternative can still leave many items above a
positive. BPR returned 0.72 previously viewed listings per top ten on average.
The [recent-views control](../recent/daily.csv) achieved 0.10498 NDCG@10 and
0.11287 Recall@100 using previously viewed items alone.

## Development experiment on day −6

Each run used the same 5,000 requests, of which 3,107 had eligible targets.
This day preceded the five benchmark days. All runs here used one day of
history. The commands below set it explicitly because BPR now defaults to seven.

| Run | NDCG@10 | Recall@100 |
| --- | ---: | ---: |
| [16 factors, 8 epochs](epochs8/summary.json) | 0.01241 | 0.05687 |
| [16 factors, 24 epochs](epochs24/summary.json) | 0.01599 | 0.07626 |
| [64 factors, 8 epochs](factors64/summary.json) | 0.04351 | 0.12025 |
| [Recent views](recent/summary.json) | 0.10144 | 0.11337 |

To reproduce these runs from the repository root in PowerShell, activate the
project environment and run the following commands.

```powershell
$days = @('--start-day', '-6', '--end-day', '-6', '--history-days', '1')
python evaluate.py @days --model bpr --output evaluation/bpr_audit/epochs8
python evaluate.py @days --model bpr --epochs 24 --output evaluation/bpr_audit/epochs24
python evaluate.py @days --model bpr --factors 64 --output evaluation/bpr_audit/factors64
python evaluate.py @days --model recent --output evaluation/bpr_audit/recent
```

Increasing the factor count helped more on this day than tripling the epoch
count. The model uses the same initialization scale per coordinate for both
sizes, so changing dimension also changes the initial score distribution.
This single-day comparison cannot establish a five-day improvement.
