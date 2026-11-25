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

## Drift simulator (phase 5)

Scenarios live in `config\scenarios\*.yaml`. Each replays the production pool in
1,000-row windows (24 windows; the pool holds 19, so the last 5 reuse reshuffled rows)
with drift starting at window 6:

| scenario | what changes |
|---|---|
| `none` | nothing |
| `sudden_strong` / `sudden_weak` | age +0.6 std, hours spread x1.5, 70% of Craft-repair become Tech-support |
| `gradual_strong` / `gradual_weak` | the same, growing linearly over 8 windows |
| `sudden_concept_strong` / `sudden_concept_weak` | age -0.5 std and education +0.5 std, plus a label change the detectors cannot see |

Weak variants use strength 0.35. Every window records its ground truth (drift active,
intensity, shifted features, labels changed).

```bat
python -m driftops.simulator.offline sudden_strong --seed 200
python -m driftops.simulator.offline --all --seeds 200 201 202 203 204 --quiet
```

First look (seed 200): covariate drift is caught at once but barely changes F1
(0.689 before, 0.696 during), so feature drift alone does not mean the model got worse.
The concept scenario drops F1 to 0.602. On weak gradual drift KS reacts one window
before PSI.

## The closed loop (phase 6)

Three processes share two SQLite files (`state\predictions.db`, `state\control.db`):

| process | command | job |
|---|---|---|
| inference API | `uvicorn driftops.services.inference.app:app --port 8001` | serve, log, hot reload |
| monitor | `python -m driftops.services.monitor.worker` | analyse each 1,000-row window, store explainer data, Prometheus gauges on :9101 |
| retrain worker | `python -m driftops.services.retrain.worker` | policy, challenger, validation, promotion, live check, rollback |

Before the first run, `python -m driftops.services.bootstrap` records the initial
reference (the training split plus the champion's probabilities, used for prediction
drift). Replay a scenario through the running API with
`python -m driftops.services.traffic sudden_concept_strong --seed 200`.

Policy: trigger on one high-severity window, or three medium ones in a row, when enough
of the methods that can see the change agree (2, or 1 if only PSI can see it). Then wait
for 4,000 labelled rows since drift began, train a challenger (standard recipe: recent
rows weighted 5x plus 5,000 older rows), validate both models on the newest 20% of those
rows, and promote only for at least +0.01 F1 without a big latency increase. After a
promotion the monitor compares against the post-drift rows, and once 1,000 fresh labelled
rows arrive, the new model's live F1 is compared with what the old champion would have
scored on the same rows; if it is lower, the system rolls back. Cooldown: 3 windows after
an attempt, 10 after a rollback.

Real run (seed 200, `sudden_concept_strong`, drift from window 7):

| windows | served by | live F1 |
|---|---|---|
| 1-6, no drift | v1 | 0.66-0.71 |
| 7-12, drift | v1 | 0.56-0.63 |
| 13-24, after promotion | v2 | 0.59-0.69 (mean 0.66) |

Events: drift confirmed at window 7 (3 of 3 agree) -> 4,000 labels by window 9 ->
challenger v2 F1 0.647 vs 0.543 on validation -> promoted -> live check passed (0.645 vs
0.599 on the same 1,000 rows). Recovery is partial: pre-drift F1 was about 0.69.

`driftops.services.reset.reset()` pauses both workers and waits for them to confirm,
clears the log, window numbering and policy state, points `champion` back at v1, reloads
the API and restores the first reference before unpausing. The app's Reset button
(phase 7) calls it.

## One URL with Docker (phase 7)

```bat
docker compose up -d --build
```

Then open http://localhost:8080. Everything else is behind that address.

| service | what it runs |
|---|---|
| `mlflow` | MLflow 2.18 registry (SQLite + served artifacts), internal only |
| `bootstrap` | one-off: downloads the data into `.\data` if it is empty, trains and registers v1 if the registry has no champion, records the first reference |
| `inference` | the inference API, internal only |
| `monitor`, `retrain` | the two workers |
| `gateway` | the app and `/api/*` on port 8080 |
| `prometheus`, `grafana` | optional: `docker compose --profile observability up -d` (ports 9090, 3000) |

All services share one image, built once. The first start takes a few minutes: the build,
then about a minute of training inside the container. The Docker registry is separate
from the local `state\mlflow.db`, so Docker gets its own v1. SQLite files live on the
named volume `state` and MLflow on `mlflow`. To wipe Docker's state completely, run
`docker compose down -v`. The app's Reset button is gentler: it keeps v1 and the
registry history.

Development without Docker (five cmd windows, venv active, after `dvc repro`):

```bat
python -m driftops.services.bootstrap
uvicorn driftops.services.inference.app:app --port 8001
python -m driftops.services.monitor.worker
python -m driftops.services.retrain.worker
uvicorn driftops.services.gateway.app:app --port 8080
cd frontend && npm install && npm run dev
```

`npm run dev` serves the app on http://localhost:5173 and forwards `/api` to the gateway.

Gateway endpoints: status, windows, per-feature explainer data
(`/api/windows/{id}/features/{feature}`), heat grid, events and the live stream
(`/api/stream`, Server-Sent Events), performance, traffic, models (registry, aliases,
attempts), model upload, scenario and CSV traffic, guided demo, manual retrain and
rollback, the auto-retrain switch, recipe choice, reset (needs `{"confirm": true}`) and
results.

## The app (phase 8)

React 18, Vite 5, Tailwind 4.1.4 and Framer Motion, with d3 used only for scales and line
shapes. The font (Recursive) is bundled, so the app works offline. Every picture is drawn
from gateway data, and live updates arrive over Server-Sent Events (with polling when the
stream drops).

| page | what it shows |
|---|---|
| Loop | the eight-stage loop circuit with the active stage pulsing and current flowing into it; narrated captions; the guided demo and Reset; the window strip, model-version lane and live F1; a plain-language log; the limitations |
| How drift is measured | feature picker and window picker; animated PSI (bins morph, per-bin terms, gauge), KS (CDFs, the D gap, p against alpha) and Wasserstein (histograms, earth moving by quantile, cumulative-difference area, cost against threshold) explainers; a features x methods x windows heat grid |
| Decisions | the rule in words, the current policy state, the votes / agreement / streak / policy action per window, the auto-retrain switch, recipe choice, manual retrain and rollback, retraining attempts with their live checks |
| Models | serving version, registry with aliases and metrics, promotion history, joblib upload with checks and a warning |
| Traffic | request rate and latency percentiles, rows by model version, scenario replay, CSV upload with drift sliders, score one person |
| Results | experiment results (phase 9) |

Motion respects `prefers-reduced-motion`: explainers jump to their final frame and the
current stops flowing.

## Checks

```bat
ruff check .
ruff format --check .
pytest -q
```

## Committing

pre-commit hooks rewrite files and abort the first commit. Run
`pre-commit run --all-files` twice, then `git add -A`, then commit once.
