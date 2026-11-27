# Intelligent ML Model Monitoring and Automated Retraining Platform

Multi-method drift detection (PSI, KS, Wasserstein) in a closed MLOps loop: serve a model,
watch live data, detect and explain drift, decide whether to retrain, train a challenger,
validate it against the champion, promote or keep it, verify it live, and roll back if it
disappoints. Everything is visible, live and animated, at one URL.

Group C12, Major Project-I, Sem VII, 2026-27. Guide: Ms. Archana Rasal.

**Live demo:** https://sohamkoli29-drift-loop.hf.space (free Hugging Face Space; it sleeps when
unused and takes about a minute to wake)

![Architecture](docs/architecture.png)

## Run it

```bat
git clone https://github.com/sohamkoli29/ml-drift-monitoring.git
cd ml-drift-monitoring
docker compose up -d --build
```

Open **http://localhost:8080** and press **Run the guided demo**. The first start takes a few
minutes (image build, then about a minute of training inside the container).

- Full Windows walkthrough from a fresh clone: [docs/cold-start-windows.md](docs/cold-start-windows.md)
- 8-minute examiner demo using only the browser: [docs/demo-script.md](docs/demo-script.md)
- Optional Prometheus and Grafana: `docker compose --profile observability up -d` (ports 9090 and 3000). The app does not need them.
- Free public deployment as one container on Hugging Face Spaces: [docs/deploy-huggingface.md](docs/deploy-huggingface.md)

![How drift is fixed tab](docs/screenshot-how-drift-is-fixed.png)

*The "How drift is fixed" tab replays one real retraining attempt step by step.*

## What is inside

| part | where | what it does |
|---|---|---|
| Data | `src/driftops/data`, `dvc.yaml` | UCI Adult (OpenML "adult" v2), `fnlwgt` dropped, stratified 40/40/20 split with seed 42: reference (training and drift reference, 19,536 rows), production pool (19,537), holdout (9,769) |
| Model | `src/driftops/model` | scikit-learn pipeline (median impute + scale, most-frequent impute + one-hot) and a classifier chosen by 5-fold CV F1 on the reference split only. Gradient boosting wins (CV F1 0.680 ± 0.011); holdout F1 **0.685**, accuracy 0.866, ROC AUC 0.919 |
| Registry | MLflow 2.18 | aliases only (`champion`, `previous`, `challenger`); models are loaded by resolved version number |
| Detectors | `src/driftops/drift` | PSI (all 13 features, quantile or category bins, `__OTHER__` for unseen values), KS (5 numeric, p against a calibrated α), Wasserstein (5 numeric, divided by the reference std, per-feature thresholds). Calibrated on drift-free windows (seeds 0-9), verified on seeds 100-104 |
| Inference API | `services/inference` | `/predict`, `/predict/batch`, `/labels`, `/health`, `/live`, `/model-info`, `/reload`, `/metrics`; logs every prediction to SQLite (WAL) |
| Monitor | `services/monitor` | 1,000-row windows: detector scores, severity, agreement, top-3 features in plain words, prediction drift, and the data behind every animation |
| Retrain worker | `services/retrain` | policy, challenger training, validation, promotion, live check, rollback, cooldowns |
| Gateway | `services/gateway` | the React app, every `/api/*` route, and the live event stream (SSE) |
| Simulator | `src/driftops/simulator`, `config/scenarios` | none, sudden, gradual, sudden_concept; strong and weak variants; ground truth per window |
| App | `frontend` | React 18, Vite, Tailwind 4.1.4, Framer Motion; d3 for scales only. Tabs: Loop, How drift is measured (animated PSI, KS and Wasserstein), How drift is fixed (one real retraining attempt step by step), Decisions, Models, Traffic, Results |
| Experiments | `src/driftops/experiments`, `results` | detector comparison, recovery, overhead, load test, Evidently cross-check |

### The retraining policy

1. A window qualifies when its severity (from PSI) is medium or high and enough of the
   detectors that can see the change agree: 2, or 1 when only PSI can see it (drift in
   categorical features only).
2. Retraining starts after one high-severity qualifying window, or 3 qualifying windows in a row.
3. The worker waits for 4,000 labelled rows since drift began.
4. The challenger trains on those rows (minus the newest 20%) plus a sample of older data:
   standard recipe 5,000 rows with recent rows weighted 5x, or strong recipe 2,000 rows weighted 15x.
5. Both models are scored on the newest 20%. The challenger is promoted only if its F1 is at
   least the champion's + 0.01 and it is at most 1.5x slower per row (a gap under 0.02 ms per
   row always passes, so timer noise on a fast model cannot block it).
6. On promotion the old champion becomes `previous`, the API hot-reloads, and the monitor's
   reference becomes the post-drift rows.
7. After 1,000 fresh labelled rows, the new model's live F1 is compared with what the old
   champion would have scored on the same rows. If it is lower, everything rolls back.
8. Cooldown: 3 windows after any attempt, 10 after a rollback.

## Results

All numbers come from `python -m driftops.experiments.run_all` (seeds 200-204, never used
for calibration) and are shown, with uncertainty, on the app's Results page. Mean ± std across 5 seeds.

**Detection.** Strong drift is caught in the first or second drifted window by PSI, KS and
Wasserstein alike, so strong drift does not separate them. Weak gradual drift does: mean
delay KS 1.2, PSI 2.0, Wasserstein 2.4 windows. With no drift at all, the share of windows
with a false alarm was PSI 0.0%, KS 3.3%, Wasserstein 0.8%.

**A limit of the specified rule.** On weak concept drift PSI never reached medium in any
seed, so the 2-of-3 vote never fired, although KS (delay 0.4) and Wasserstein (0.8) both
detected it. Window severity comes from PSI alone, so PSI acts as a gate.

**Labels versus features.** An EWMA control chart on the live error rate (the label-based
baseline from the literature review) never fired on pure feature drift and caught weak
concept drift only after 4.8 windows on average. The feature methods and the error-rate
chart see different things.

**Retraining** (strong concept drift, F1 over the last 8 windows):

| arm | F1 |
|---|---|
| never retrain | 0.602 ± 0.008 |
| standard recipe | 0.670 ± 0.017 |
| strong recipe | 0.673 ± 0.019 |

Pre-drift F1 was 0.691, so recovery is partial, and the two recipes are within noise of each
other. On weak concept drift the loop never triggered, so retraining changed nothing. On
feature-only drift (labels unchanged) it triggered 37 attempts: 34 challengers were
rejected, 3 were promoted on validation noise, and 2 of those were rolled back by the live check.

**Cost.** Analysing one 1,000-row window takes about 41 ms for detectors, severity and
explanation, plus 41 ms for the animation data, off the request path (the model takes about
8.5 ms to score the same rows). Under a 20-user Locust test the API served 55.5 requests/s
alone and 52.6 with the monitor and retrain worker running, with 0 failures (workspace
machine, 2 CPUs, Locust on the same machine).

**Cross-check.** KS p-values match Evidently 0.4.40 exactly. PSI falls on the same side of
0.10 in 97.5% of 120 feature-windows; values differ because Evidently picks its own bins.

## Limitations

- The detectors see feature drift only. A pure change in who earns over 50K is invisible to them.
- In simulation, labels arrive instantly; in real use they arrive late, delaying every retrain.
- Every scenario replays one pool of about 19,500 rows, so windows from different seeds are
  not independent, and windows 20-24 reuse reshuffled rows.
- The validation slice is about 800 rows, so F1 moves by roughly ±0.03 from sampling alone,
  more than the 0.01 promotion margin. That is why every promotion is checked live.
- Window severity comes from PSI only, which makes PSI a gate for the vote (see Results).
- One model with a fixed 13-feature schema; all timings are from one machine.
- Uploading a joblib model runs code from that file; only upload your own files.

## What has not been verified

Everything else in this README was run and its output checked. These were not:

- **Published retraining numbers and the latest latency rule.** The Results above were
  produced before the 0.02 ms-per-row allowance was added to the latency check. The
  experiments have not been re-run with it, so the attempt counts on feature-only drift
  may differ slightly.
- **Docker.** The compose stack built and ran on the project laptop (Windows, Docker
  Desktop) for the demo, the live stream and the explainers. A rebuild with the latest
  changes, and the optional Prometheus and Grafana profile, are untested.
- **Hugging Face Space.** The single-container launcher (`python -m driftops.services.allinone`)
  ran in the build workspace; the image `docker/space/Dockerfile` has not been built on
  Hugging Face.
- **GitHub Actions.** Every step the workflow runs (ruff, format check, pytest on Python 3.10
  and 3.11, `npm ci` + build, `docker compose config`) passed in the build workspace, but a
  green run on GitHub has not been confirmed.
- **Experiments on Windows.** All published numbers come from the Linux build workspace
  (2 CPUs) using the same OpenML data and seeds.
- **Cold start** end to end on a machine that has never had the project.
- **Browsers** other than Chrome; screen readers beyond the automated axe-core audit
  (0 violations on every page) and keyboard checks.

## Development

Windows cmd, Python 3.10:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements\dev.txt
pip install -e . --no-deps
dvc repro
pytest -q
ruff check .
```

`dvc repro` runs download, split, profile, train and calibrate. Without Docker, start each
service in its own window (venv active):

```bat
python -m driftops.services.bootstrap
uvicorn driftops.services.inference.app:app --port 8001
python -m driftops.services.monitor.worker
python -m driftops.services.retrain.worker
uvicorn driftops.services.gateway.app:app --port 8080
cd frontend && npm install && npm run dev
```

Or run all four services in one window with `python -m driftops.services.allinone`
(gateway on port 7860, or set `PORT`; it serves the built app from `frontend\dist`).

`npm run dev` serves the app at http://localhost:5173 and forwards `/api` to the gateway.

Experiments:

```bat
python -m driftops.experiments.run_all
python -m driftops.simulator.offline sudden_concept_strong --seed 200 --version 1
```

The load test needs Locust (`pip install locust==2.32.4` in a separate venv, then
`set LOCUST_BIN=...\locust.exe` and `python -m driftops.experiments.loadtest`). The Evidently
cross-check also needs its own venv; see `src\driftops\experiments\evidently_check.py`.

pre-commit hooks rewrite files and abort the first commit: run `pre-commit run --all-files`
twice, then `git add -A`, then commit once.
