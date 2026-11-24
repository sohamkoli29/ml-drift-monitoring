"""Train the first champion: compare candidates by 5-fold CV F1 on the reference set only,
fit the winner on the full reference set, score it once on the holdout, log everything to
MLflow, register version 1 and point the ``champion`` alias at it.

Usage: python -m driftops.model.train [--force-champion]
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from driftops.config import DATA_DIR, SPLITS_DIR, all_features, params, target_name
from driftops.data.io import read_frame
from driftops.model.pipeline import algorithm_name, build_pipeline
from driftops.model.profile import build_profile
from driftops.model.registry import CHAMPION, MlflowRegistry, ensure_experiment, tracking_uri

METRICS_PATH = DATA_DIR / "metrics" / "train.json"


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return df[all_features()], df[target_name()].to_numpy()


def compare_candidates(x: pd.DataFrame, y: np.ndarray, seed: int) -> dict[str, dict[str, float]]:
    cfg = params()["model"]
    folds = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    out = {}
    for name in cfg["candidates"]:
        start = time.perf_counter()
        scores = cross_val_score(build_pipeline(name, seed), x, y, cv=folds, scoring="f1")
        out[name] = {
            "cv_f1_mean": float(scores.mean()),
            "cv_f1_std": float(scores.std()),
            "cv_seconds": round(time.perf_counter() - start, 1),
        }
        print(f"  {name:22s} CV F1 {scores.mean():.4f} +- {scores.std():.4f}")
    return out


def fit(
    name: str, x: pd.DataFrame, y: np.ndarray, seed: int, sample_weight: np.ndarray | None = None
) -> Pipeline:
    pipe = build_pipeline(name, seed)
    if sample_weight is None:
        pipe.fit(x, y)
    else:
        pipe.fit(x, y, clf__sample_weight=sample_weight)
    return pipe


def latency_ms(pipe: Pipeline, x: pd.DataFrame, n_single: int = 50) -> dict[str, float]:
    """p50 single-row latency and per-row cost of a 1,000-row batch, in milliseconds."""
    sample = x.head(1000)
    pipe.predict_proba(sample.head(5))  # warm up
    singles = []
    for i in range(min(n_single, len(sample))):
        start = time.perf_counter()
        pipe.predict_proba(sample.iloc[[i]])
        singles.append((time.perf_counter() - start) * 1000)
    start = time.perf_counter()
    pipe.predict_proba(sample)
    batch = (time.perf_counter() - start) * 1000 / len(sample)
    return {"latency_p50_ms": float(np.median(singles)), "batch_ms_per_row": float(batch)}


def evaluate(pipe: Pipeline, x: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    proba = pipe.predict_proba(x)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "f1": float(f1_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)) if len(set(y)) > 1 else float("nan"),
    }


def log_and_register(
    pipe: Pipeline,
    x_sample: pd.DataFrame,
    run_params: dict[str, Any],
    metrics: dict[str, float],
    profile: dict[str, Any],
    tags: dict[str, str],
) -> tuple[str, str]:
    """Log a fitted pipeline to MLflow and register it. Returns (version, run_id)."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    cfg = params()["model"]
    mlflow.set_tracking_uri(tracking_uri())
    ensure_experiment(cfg["experiment"])
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name=tags.get("role", "train")) as run:
        mlflow.log_params(run_params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if np.isfinite(v)})
        mlflow.set_tags(tags)
        signature = infer_signature(x_sample, pipe.predict_proba(x_sample)[:, 1])
        info = mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            signature=signature,
            input_example=x_sample.head(3),
            registered_model_name=cfg["registered_name"],
        )
        mlflow.log_dict(profile, "reference_profile.json")
        version = str(info.registered_model_version)
    registry = MlflowRegistry(cfg["registered_name"])
    for key, value in tags.items():
        registry.client.set_model_version_tag(cfg["registered_name"], version, key, value)
    return version, run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-champion", action="store_true", help="move champion to v-new")
    args = parser.parse_args()

    cfg = params()
    seed = cfg["seed"]
    reference = read_frame(SPLITS_DIR / "reference.parquet")
    holdout = read_frame(SPLITS_DIR / "holdout.parquet")
    x_ref, y_ref = xy(reference)
    x_hold, y_hold = xy(holdout)

    print(f"Comparing candidates on {len(x_ref)} reference rows (5-fold CV F1):")
    cv = compare_candidates(x_ref, y_ref, seed)
    best = max(cv, key=lambda k: cv[k]["cv_f1_mean"])
    pipe = fit(best, x_ref, y_ref, seed)
    hold = evaluate(pipe, x_hold, y_hold)
    lat = latency_ms(pipe, x_hold)
    print(f"Best: {best} -> holdout F1 {hold['f1']:.4f}, accuracy {hold['accuracy']:.4f}")

    run_params = {"algorithm": algorithm_name(pipe), "candidate": best, "seed": seed}
    run_params["train_rows"] = len(x_ref)
    metrics = {f"holdout_{k}": v for k, v in hold.items()} | lat
    for name, res in cv.items():
        metrics[f"cv_f1_{name}"] = res["cv_f1_mean"]
    profile = build_profile(reference)
    version, run_id = log_and_register(
        pipe,
        x_ref.head(50),
        run_params,
        metrics,
        profile,
        {"role": "initial", "algorithm": algorithm_name(pipe), "trained_on": "reference"},
    )
    registry = MlflowRegistry(cfg["model"]["registered_name"])
    if registry.resolve(CHAMPION) is None or args.force_champion:
        registry.set_alias(CHAMPION, version)
    champion = registry.resolve(CHAMPION)
    print(f"Registered version {version} (run {run_id[:8]}); champion is version {champion}")

    summary = {
        "candidates": cv,
        "best": best,
        "holdout": hold,
        "latency": lat,
        "version": version,
        "champion": champion,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
