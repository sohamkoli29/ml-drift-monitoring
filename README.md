# Intelligent ML Model Monitoring and Automated Retraining Platform

Multi-method drift detection (PSI, KS, Wasserstein) with a closed MLOps loop: serve,
monitor, detect, explain, retrain, validate, promote or keep, verify live, roll back.

Group C12 · Major Project-I · Sem VII · 2026-27 · Guide: Ms. Archana Rasal

> Work in progress. This README grows with each build phase. Anything not yet run on
> Windows is marked "untested".

## Set up (Windows cmd, Python 3.10)

```bat
python --version
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements\dev.txt
pip install -e . --no-deps
pre-commit install
```

## Get the data (phase 1)

```bat
dvc repro
```

This downloads UCI Adult (OpenML "adult" v2), drops `fnlwgt`, and writes stratified
splits with seed 42 into `data\splits\`:

| split | share | rows | use |
|---|---|---|---|
| reference | 40% | 19,536 | training set and drift reference |
| production | 40% | 19,537 | replayed as a live stream |
| holdout | 20% | 9,769 | final validation only |

If OpenML can't be reached, the download falls back to a GitHub copy of the same
48,842-row file and checks the row count and the 23.9% positive rate. Force a source with
`set DRIFTOPS_DATA_SOURCE=openml` or `mirror`.

## Train and register the first model (phase 2)

```bat
dvc repro
```

The `profile` stage writes `data\profile\reference_profile.json` (bin edges and shares
the monitor compares against). The `train` stage compares logistic regression, random
forest and gradient boosting by 5-fold CV F1 on the reference split only, fits the winner
on the whole reference split, scores it once on the holdout, logs it to MLflow
(`state\mlflow.db`, artifacts in `state\mlartifacts`), registers it as `adult-income`
and points the `champion` alias at it. Every `train` run registers a new version; the
alias only moves on the first one, or with `python -m driftops.model.train --force-champion`.

Result on the project laptop (Windows, Python 3.10, OpenML data, seed 42):

| model | CV F1 (reference, 5-fold) |
|---|---|
| logistic regression | 0.652 ± 0.014 |
| random forest | 0.678 ± 0.007 |
| gradient boosting | 0.680 ± 0.011 |

Gradient boosting won; holdout F1 0.685, accuracy 0.866, ROC AUC 0.919.

## Inference API (phase 3)

```bat
uvicorn driftops.services.inference.app:app --port 8001
```

| endpoint | what it does |
|---|---|
| `POST /predict` | score one record, log it, return `log_id` |
| `POST /predict/batch` | score up to 5,000 records, return `first_log_id` |
| `POST /labels` | attach ground truth: `{"first_log_id": 2, "labels": [0, 1]}` or `{"items": [...]}` |
| `GET /health` | 200 when a model is loaded, 503 with the reason otherwise |
| `GET /live` | process is up |
| `GET /model-info` | serving version, algorithm, feature names |
| `POST /reload` | resolve `champion` to a version and hot-swap to it |
| `GET /metrics` | Prometheus counters, latency histogram, serving version |

Every prediction goes to `state\predictions.db` (SQLite, WAL mode): features, prediction,
probability, model version, latency and a nullable label. If the registry has no
champion yet, the API still starts, reports 503 on `/health`, and retries every 10 s.

## Drift detectors (phase 4)

Three detectors share one interface, `score(reference, current) -> {feature: FeatureScore}`:

| detector | features | score | flagged when |
|---|---|---|---|
| PSI | all 13 | sum of (q - p) ln(q / p) over reference bins | PSI >= 0.10 |
| KS | 5 numeric | KS statistic D | p < calibrated alpha |
| Wasserstein | 5 numeric | earth mover's distance / reference std | above a per-feature threshold |

`python -m driftops.drift.calibrate` (also the `calibrate` DVC stage) compares the
reference split with no-drift windows (1,000 rows of the shuffled production pool) to
set the KS alpha and the Wasserstein thresholds, aiming for at most 5% of clean windows
raising an alarm. Result: KS alpha 0.0250; Wasserstein thresholds age 0.105, education_num 0.090, capital_gain 0.074, capital_loss 0.086, hours_per_week 0.103.

Share of clean windows where the detector flagged any feature (calibration seeds 0-9,
190 windows; unseen verification seeds 100-104, 95 windows):

| detector | before, calibration | before, verification | after, calibration | after, verification |
|---|---|---|---|---|
| psi | 0.0% | 0.0% | 0.0% | 0.0% |
| ks | 7.9% | 10.5% | 5.3% | 3.2% |
| wasserstein | 3.7% | 3.2% | 5.3% | 7.4% |

Calibration fixes KS, which raised too many false alarms at alpha 0.05 (5 features are
tested at once). For Wasserstein the default 0.10 was already strict, so calibration
loosened it to the 5% target and the unseen seeds came out at 7.4%. With 95 windows
that is within about one standard error of 5%. Windows reuse one data pool, so they are
not independent.

Per window, the analysis also produces a severity level (none, medium or high), which
detectors agree, which detectors could see the flagged features, the top-3 features by
PSI with a plain-language description of the change, and the data the explainer
animations draw (bin shares and PSI terms, CDFs and the KS gap, histograms and the
Wasserstein cumulative-difference profile). That data is about 37 KB per window for all
13 features.

## Checks

```bat
ruff check .
ruff format --check .
pytest -q
```

## Committing

pre-commit hooks rewrite files and abort the first commit. Run
`pre-commit run --all-files` twice, then `git add -A`, then commit once.
