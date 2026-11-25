"""Detector comparison: every scenario x detector (+ 2-of-3 vote, + EWMA baseline) x seed.

A window "alarms" for a detector when its severity is medium or high. The 2-of-3 vote
alarms when the window would count for the retraining policy (severity medium or worse
and enough applicable detectors agree). The EWMA baseline is different in kind: it
watches the model's live error rate (it needs labels) instead of the features.

Window-level metrics against the simulator's ground truth (drift active or not):
precision, recall, F1, MCC, false-alarm rate (alarms on drift-free windows, including
every alarm before onset) and detection delay (windows from onset to the first alarm at
or after onset). Results use the unseen seeds 200-204.

Usage: python -m driftops.experiments.detection
"""

from __future__ import annotations

import math
import time
from typing import Any

import pandas as pd
from sklearn.metrics import f1_score

from driftops.config import ROOT, SPLITS_DIR, all_features, params
from driftops.data.io import read_frame
from driftops.drift.analysis import analyse_window, explanation_scores
from driftops.drift.detectors import default_detectors
from driftops.services.retrain.policy import qualifies
from driftops.simulator.offline import load_champion
from driftops.simulator.runner import generate
from driftops.simulator.scenarios import available, load

RESULTS = ROOT / "results"
METHODS = ["psi", "ks", "wasserstein", "vote_2of3", "ewma_error"]


class EwmaErrorChart:
    """EWMA control chart on the per-window error rate (Roberts 1959).

    Centre line p0 = the model's error rate on the holdout split; a window alarms when the
    EWMA exceeds p0 + L * sigma_ewma, with sigma for a window of n rows."""

    def __init__(self, p0: float, n: int, lam: float = 0.3, limit: float = 3.0) -> None:
        self.p0, self.lam = p0, lam
        sigma = math.sqrt(p0 * (1 - p0) / n)
        self.ucl = p0 + limit * sigma * math.sqrt(lam / (2 - lam))
        self.z = p0

    def update(self, error_rate: float) -> bool:
        self.z = self.lam * error_rate + (1 - self.lam) * self.z
        return self.z > self.ucl


def window_rows(scenario, seed, reference, pool, model, detectors, p0) -> list[dict]:
    size = params()["monitor"]["window_size"]
    chart = EwmaErrorChart(p0, size)
    rows = []
    for window, truth in generate(scenario, reference, pool, seed, size):
        result = analyse_window(reference, window, detectors)
        pred = (model.predict_proba(window[all_features()])[:, 1] >= 0.5).astype(int)
        err = float((pred != window["income"].to_numpy()).mean())
        alarms = {
            d: result["detectors"][d]["level"] != "none" for d in ("psi", "ks", "wasserstein")
        }
        alarms["vote_2of3"] = qualifies(
            {
                "severity": result["severity"],
                "n_agreeing": result["n_agreeing"],
                "n_applicable": result["n_applicable"],
            }
        )[0]
        alarms["ewma_error"] = chart.update(err)
        top = [t["feature"] for t in result["top_features"]]
        rows.append(
            {
                "scenario": scenario.name,
                "seed": seed,
                "window": truth.window,
                "drift_active": truth.drift_active,
                "intensity": truth.intensity,
                "onset": scenario.onset,
                "f1": float(f1_score(window["income"], pred)),
                "error_rate": err,
                **{f"alarm_{k}": v for k, v in alarms.items()},
                **explanation_scores(top, truth.shifted_features),
            }
        )
    return rows


def score(group: pd.DataFrame, method: str) -> dict[str, Any]:
    y = group["drift_active"].to_numpy(bool)
    a = group[f"alarm_{method}"].to_numpy(bool)
    tp, fp = int((a & y).sum()), int((a & ~y).sum())
    fn, tn = int((~a & y).sum()), int((~a & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if y.any() else None)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else None
    onset = int(group["onset"].iloc[0])
    after = group[(group["window"] >= onset) & group[f"alarm_{method}"]]
    delay = int(after["window"].min() - onset) if len(after) and y.any() else None
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "mcc": mcc,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
        "delay_windows": delay,
        "detected": delay is not None if y.any() else None,
    }


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (sc, method), g in per_seed.groupby(["scenario", "method"], sort=False):
        row = {"scenario": sc, "method": method, "seeds": len(g)}
        for m in ["precision", "recall", "f1", "mcc", "false_alarm_rate", "delay_windows"]:
            vals = g[m].dropna().astype(float)
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else None
            row[f"{m}_std"] = (
                float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) else None)
            )
        row["detected_seeds"] = (
            int(g["detected"].fillna(False).sum()) if g["detected"].notna().any() else None
        )
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    cfg = params()
    seeds = cfg["experiments"]["seeds"]
    reference = read_frame(SPLITS_DIR / "reference.parquet")
    pool = read_frame(SPLITS_DIR / "production.parquet")
    holdout = read_frame(SPLITS_DIR / "holdout.parquet")
    model = load_champion("1")
    if model is None:
        raise SystemExit("Model v1 is not in the registry. Run `dvc repro` first.")
    p0 = float(
        (
            (model.predict_proba(holdout[all_features()])[:, 1] >= 0.5).astype(int)
            != holdout["income"]
        ).mean()
    )
    detectors = default_detectors()
    rows, start = [], time.time()
    for name in available():
        sc = load(name)
        for seed in seeds:
            rows += window_rows(sc, seed, reference, pool, model, detectors, p0)
        print(f"{name}: done ({time.time() - start:.0f} s)")
    windows = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    windows.to_csv(RESULTS / "detection_windows.csv", index=False, lineterminator="\n")
    per_seed = []
    for (sc, seed), g in windows.groupby(["scenario", "seed"], sort=False):
        for method in METHODS:
            per_seed.append({"scenario": sc, "seed": seed, "method": method, **score(g, method)})
    per_seed = pd.DataFrame(per_seed)
    per_seed.to_csv(RESULTS / "detection_per_seed.csv", index=False, lineterminator="\n")
    summary = summarise(per_seed)
    summary.to_csv(RESULTS / "detection_summary.csv", index=False, lineterminator="\n")
    expl = (
        windows[windows["drift_active"]]
        .groupby("scenario")[["precision_at_k", "recall_at_k"]]
        .agg(["mean", "std"])
    )
    expl.columns = [f"{a}_{b}" for a, b in expl.columns]
    expl.reset_index().to_csv(RESULTS / "explainability.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 160)
    print(
        summary[
            [
                "scenario",
                "method",
                "f1_mean",
                "false_alarm_rate_mean",
                "delay_windows_mean",
                "detected_seeds",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(f"EWMA centre line (v1 holdout error rate): {p0:.4f}")


if __name__ == "__main__":
    main()
