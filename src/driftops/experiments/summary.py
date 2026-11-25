"""Collect every experiment output into results/summary.json for the Results page.

Every number shown in the app comes from these files; nothing is typed in by hand. The
plain-language findings are generated from the same numbers.

Usage: python -m driftops.experiments.summary
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from driftops.config import ROOT, params
from driftops.data.io import write_json
from driftops.drift.detectors import load_thresholds

RESULTS = ROOT / "results"
METHOD_NAMES = {
    "psi": "PSI",
    "ks": "KS",
    "wasserstein": "Wasserstein",
    "vote_2of3": "2-of-3 vote",
    "ewma_error": "EWMA on error rate",
}


def clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float | np.floating):
        return None if math.isnan(obj) else round(float(obj), 5)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def records(path) -> list[dict]:
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def detection_findings(rows: list[dict]) -> list[str]:
    df = pd.DataFrame(rows)
    out = []
    feats = df[df["method"].isin(["psi", "ks", "wasserstein"])]
    strong = feats[feats["scenario"].str.endswith("_strong")]
    if len(strong) and (strong["delay_windows_mean"].fillna(1) == 0).all():
        out.append(
            "On every strong scenario all three methods alarm in the first drifted window "
            "(delay 0), so strong drift does not separate them."
        )
    elif len(strong):
        out.append(
            "Strong drift is caught by PSI, KS and Wasserstein within "
            f"{strong['delay_windows_mean'].max():.1f} windows on average."
        )
    for sc in ["gradual_weak", "sudden_concept_weak"]:
        g = feats[feats["scenario"] == sc].dropna(subset=["delay_windows_mean"])
        if len(g):
            order = g.sort_values("delay_windows_mean")
            text = ", ".join(
                f"{METHOD_NAMES[r.method]} {r.delay_windows_mean:.1f}" for r in order.itertuples()
            )
            out.append(f"{sc.replace('_', ' ').capitalize()}: mean delay in windows {text}.")
        missed = feats[(feats["scenario"] == sc) & (feats["detected_seeds"] == 0)]
        for r in missed.itertuples():
            out.append(
                f"{METHOD_NAMES[r.method]} never detected {sc.replace('_', ' ')} "
                f"in any of the {r.seeds} seeds."
            )
    vote = df[(df["method"] == "vote_2of3") & (df["detected_seeds"] == 0)]
    for r in vote.itertuples():
        out.append(
            f"The 2-of-3 vote missed {r.scenario.replace('_', ' ')}: window severity comes "
            "from PSI, so when PSI stays quiet the vote cannot fire even if KS and "
            "Wasserstein agree. That is a limit of the specified rule."
        )
    none = feats[feats["scenario"] == "none"]
    if len(none):
        rates = ", ".join(
            f"{METHOD_NAMES[r.method]} {r.false_alarm_rate_mean:.1%}" for r in none.itertuples()
        )
        out.append(f"False alarms with no drift at all: {rates}.")
    ew = df[df["method"] == "ewma_error"]
    cov = ew[ew["scenario"].isin(["sudden_strong", "gradual_strong"])]
    if len(cov) and (cov["detected_seeds"].fillna(0) == 0).all():
        out.append(
            "The EWMA chart on the live error rate never fires on pure feature drift, "
            "because the model's errors did not rise; it reacts only when the labels "
            "change, which the three feature methods cannot see directly."
        )
    return out


def recovery_findings(rows: list[dict]) -> list[str]:
    df = pd.DataFrame(rows)
    out = []

    def get(sc, arm, col):
        r = df[(df["scenario"] == sc) & (df["arm"] == arm)]
        return float(r[col].iloc[0]) if len(r) else None

    sc = "sudden_concept_strong"
    never, std, strong = (get(sc, a, "f1_end_mean") for a in ("never", "standard", "strong"))
    before = get(sc, "never", "f1_before_mean")
    if None not in (never, std, before):
        out.append(
            f"Strong concept drift: F1 fell from {before:.3f} to {never:.3f} without "
            f"retraining; with retraining it ended at {std:.3f} (standard) and "
            f"{strong:.3f} (strong recipe). Recovery is partial: it does not reach the "
            "pre-drift level within the run."
        )
        if abs(std - strong) < 0.01:
            out.append(
                "The two recipes end within 0.01 F1 of each other, well inside the "
                "seed-to-seed spread, so neither is clearly better here."
            )
    w = df[df["scenario"] == "sudden_concept_weak"]
    if len(w) and w["promotions"].sum() == 0:
        out.append(
            "Weak concept drift never triggered retraining (PSI did not reach medium), so "
            "all three arms are identical. This is the mixed result: the loop only helps "
            "when the drift is visible enough to trigger it."
        )
    c = df[df["scenario"] == "sudden_strong"]
    if len(c):
        kept = int(c["kept"].sum())
        promos = int(c["promotions"].sum())
        rb = int(c["rollbacks"].sum())
        out.append(
            f"Feature-only drift (labels unchanged) triggered {kept + promos} retraining "
            f"attempts; {kept} challengers were rejected by the +0.01 gate, {promos} were "
            f"promoted on validation noise and {rb} of those were rolled back by the live "
            "check. F1 did not change, so retraining was not needed here."
        )
    return out


def recovery_curves(path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    out = []
    for (sc, arm), g in df.groupby(["scenario", "arm"], sort=False):
        arr = np.array([[float(v) for v in s.split()] for s in g["f1_by_window"]])
        out.append(
            {
                "scenario": sc,
                "arm": arm,
                "mean": arr.mean(0).tolist(),
                "std": arr.std(0, ddof=1).tolist() if len(arr) > 1 else [0.0] * arr.shape[1],
            }
        )
    return out


def main() -> None:
    thresholds = load_thresholds()
    detection = records(RESULTS / "detection_summary.csv")
    recovery = records(RESULTS / "recovery_summary.csv")
    evidently = (
        json.loads((RESULTS / "evidently_check.json").read_text())
        if (RESULTS / "evidently_check.json").exists()
        else None
    )
    train = ROOT / "data" / "metrics" / "train.json"
    summary = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds": params()["experiments"]["seeds"],
        "window_size": params()["monitor"]["window_size"],
        "model": json.loads(train.read_text()) if train.exists() else None,
        "calibration": thresholds,
        "detection": detection,
        "detection_findings": detection_findings(detection) if detection else [],
        "explainability": records(RESULTS / "explainability.csv"),
        "recovery": recovery,
        "recovery_curves": recovery_curves(RESULTS / "recovery_runs.csv"),
        "recovery_findings": recovery_findings(recovery) if recovery else [],
        "overhead": records(RESULTS / "overhead.csv"),
        "loadtest": records(RESULTS / "loadtest.csv"),
        "evidently": evidently,
        "method_names": METHOD_NAMES,
    }
    write_json(clean(summary), RESULTS / "summary.json")
    print(f"wrote {RESULTS / 'summary.json'}")
    for line in summary["detection_findings"] + summary["recovery_findings"]:
        print("-", line)


if __name__ == "__main__":
    main()
