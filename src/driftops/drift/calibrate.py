"""Calibrate the KS alpha and per-feature Wasserstein thresholds on no-drift windows.

No-drift windows are 1,000-row slices of the shuffled production pool (seeds 0-9),
compared with the reference split. Both come from the same distribution, so every alarm
here is a false alarm. The goal is a window-level false-alarm rate of at most 5% per
detector, where a window alarms when any feature the detector sees is flagged. The
result is checked on unseen seeds (100-104) and written to config/thresholds.json.

Usage: python -m driftops.drift.calibrate
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from driftops.config import SPLITS_DIR, params
from driftops.data.io import read_frame, write_json
from driftops.drift.analysis import detector_severity
from driftops.drift.detectors import (
    THRESHOLDS_PATH,
    FeatureScore,
    KSDetector,
    PSIDetector,
    WassersteinDetector,
)
from driftops.simulator.stream import shuffled_windows


def collect(reference: pd.DataFrame, pool: pd.DataFrame, seeds: list[int], size: int):
    psi, ks, ws = PSIDetector(), KSDetector(alpha=0.05), WassersteinDetector(thresholds={})
    rows = []
    for seed in seeds:
        for i, window in enumerate(shuffled_windows(pool, seed, size)):
            rows.append(
                {
                    "seed": seed,
                    "window": i,
                    "psi": {f: s.score for f, s in psi.score(reference, window).items()},
                    "ks_p": {f: s.p_value for f, s in ks.score(reference, window).items()},
                    "ws": {f: s.score for f, s in ws.score(reference, window).items()},
                }
            )
    return rows


def false_alarm_rates(rows, alpha: float, w_thr: dict[str, float], psi_flag: float) -> dict:
    """Share of windows where each detector flags any feature / reaches medium severity."""
    any_flag = {"psi": [], "ks": [], "wasserstein": []}
    medium = {"psi": [], "ks": [], "wasserstein": []}
    for r in rows:
        flags = {
            "psi": {f: v >= psi_flag for f, v in r["psi"].items()},
            "ks": {f: p < alpha for f, p in r["ks_p"].items()},
            "wasserstein": {f: v > w_thr[f] for f, v in r["ws"].items()},
        }
        values = {"psi": r["psi"], "ks": r["ks_p"], "wasserstein": r["ws"]}
        for name, fl in flags.items():
            any_flag[name].append(any(fl.values()))
            scores = {f: FeatureScore(float(values[name][f]), fl[f]) for f in fl}
            medium[name].append(detector_severity(name, scores)["level"] != "none")
    return {
        name: {
            "any_feature_flagged": round(float(np.mean(any_flag[name])), 4),
            "medium_or_worse": round(float(np.mean(medium[name])), 4),
        }
        for name in any_flag
    }


def calibrate(rows, target: float, default_alpha: float, numeric: list[str]) -> dict[str, Any]:
    min_p = np.array([min(r["ks_p"].values()) for r in rows])
    alpha = float(min(default_alpha, np.quantile(min_p, target)))
    per_feature_q = 1 - target / len(numeric)
    thresholds = {}
    for f in numeric:
        scores = np.array([r["ws"][f] for r in rows])
        thresholds[f] = round(float(np.quantile(scores, per_feature_q)), 5)
    return {"ks_alpha": alpha, "wasserstein": thresholds}


def main() -> None:
    cfg = params()
    det = cfg["detectors"]
    size = cfg["monitor"]["window_size"]
    numeric = cfg["data"]["numeric"]
    reference = read_frame(SPLITS_DIR / "reference.parquet")
    pool = read_frame(SPLITS_DIR / "production.parquet")
    target = det["calibration"]["target_false_alarm"]
    default_alpha = det["ks"]["alpha"]
    default_w = {f: det["wasserstein"]["default_threshold"] for f in numeric}

    calib = collect(reference, pool, det["calibration"]["seeds"], size)
    verify = collect(reference, pool, det["calibration"]["verify_seeds"], size)
    result = calibrate(calib, target, default_alpha, numeric)
    report = {
        "target_false_alarm": target,
        "windows": {"calibration": len(calib), "verification": len(verify)},
        "before": {
            "ks_alpha": default_alpha,
            "wasserstein": default_w,
            "calibration": false_alarm_rates(calib, default_alpha, default_w, det["psi"]["flag"]),
            "verification": false_alarm_rates(verify, default_alpha, default_w, det["psi"]["flag"]),
        },
        "after": {
            "calibration": false_alarm_rates(
                calib, result["ks_alpha"], result["wasserstein"], det["psi"]["flag"]
            ),
            "verification": false_alarm_rates(
                verify, result["ks_alpha"], result["wasserstein"], det["psi"]["flag"]
            ),
        },
        "note": "No-drift windows reuse one 19,537-row pool, so they are not independent.",
    }
    out = {**result, "report": report}
    write_json(out, THRESHOLDS_PATH)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
