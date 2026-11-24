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

## Checks

```bat
ruff check .
ruff format --check .
pytest -q
```

## Committing

pre-commit hooks rewrite files and abort the first commit. Run
`pre-commit run --all-files` twice, then `git add -A`, then commit once.
