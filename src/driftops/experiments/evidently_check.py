"""Cross-check our PSI and KS against Evidently on the same windows.

Step 1 (project venv) writes the windows and our scores:
  python -m driftops.experiments.evidently_check export
Step 2 (a separate venv with evidently==0.4.40 and pyarrow, since Evidently's
dependencies clash with the app's pins) scores them with Evidently:
  python src/driftops/experiments/evidently_check.py evidently
Step 3 (project venv) compares:
  python -m driftops.experiments.evidently_check compare

Binning differs (Evidently picks its own PSI bins), so PSI values are compared by rank
correlation and by whether both cross 0.10; KS p-values should agree closely.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "results" / "raw" / "evidently"
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]


def export() -> None:
    from driftops.config import SPLITS_DIR
    from driftops.data.io import read_frame
    from driftops.drift.detectors import KSDetector, PSIDetector
    from driftops.simulator.runner import generate
    from driftops.simulator.scenarios import load

    WORK.mkdir(parents=True, exist_ok=True)
    reference = read_frame(SPLITS_DIR / "reference.parquet")
    pool = read_frame(SPLITS_DIR / "production.parquet")
    reference[NUMERIC].to_parquet(WORK / "reference.parquet")
    psi, ks = PSIDetector(), KSDetector()
    ours = []
    for name in ["none", "sudden_weak", "gradual_weak", "sudden_strong"]:
        for i, (w, _) in enumerate(generate(load(name), reference, pool, 200, 1000)):
            if i % 4:
                continue
            key = f"{name}_{i}"
            w[NUMERIC].to_parquet(WORK / f"{key}.parquet")
            p, k = psi.score(reference, w), ks.score(reference, w)
            for f in NUMERIC:
                ours.append(
                    {
                        "window": key,
                        "feature": f,
                        "psi": p[f].score,
                        "ks_p": k[f].p_value,
                        "ks_d": k[f].score,
                    }
                )
    (WORK / "ours.json").write_text(json.dumps(ours))
    print(f"exported {len(ours)} feature-windows to {WORK}")


def evidently() -> None:
    import pandas as pd
    from evidently.metrics import ColumnDriftMetric
    from evidently.report import Report

    ref = pd.read_parquet(WORK / "reference.parquet")
    keys = sorted({r["window"] for r in json.loads((WORK / "ours.json").read_text())})
    out = []
    for key in keys:
        cur = pd.read_parquet(WORK / f"{key}.parquet")
        for f in NUMERIC:
            rep = Report(
                metrics=[
                    ColumnDriftMetric(column_name=f, stattest="psi"),
                    ColumnDriftMetric(column_name=f, stattest="ks"),
                ]
            )
            rep.run(reference_data=ref, current_data=cur)
            m = rep.as_dict()["metrics"]
            out.append(
                {
                    "window": key,
                    "feature": f,
                    "ev_psi": m[0]["result"]["drift_score"],
                    "ev_ks_p": m[1]["result"]["drift_score"],
                }
            )
    (WORK / "evidently.json").write_text(json.dumps(out))
    print(f"scored {len(out)} feature-windows with Evidently")


def compare() -> None:
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    ours = pd.DataFrame(json.loads((WORK / "ours.json").read_text()))
    ev = pd.DataFrame(json.loads((WORK / "evidently.json").read_text()))
    df = ours.merge(ev, on=["window", "feature"])
    rho_psi = spearmanr(df["psi"], df["ev_psi"]).statistic
    agree_psi = float(((df["psi"] >= 0.1) == (df["ev_psi"] >= 0.1)).mean())
    lp = np.log10(df["ks_p"].clip(lower=1e-300))
    le = np.log10(df["ev_ks_p"].clip(lower=1e-300))
    rho_ks = spearmanr(lp, le).statistic
    agree_ks = float(((df["ks_p"] < 0.05) == (df["ev_ks_p"] < 0.05)).mean())
    summary = {
        "feature_windows": len(df),
        "psi_spearman": round(float(rho_psi), 4),
        "psi_same_side_of_0.10": round(agree_psi, 4),
        "ks_p_spearman": round(float(rho_ks), 4),
        "ks_same_decision_at_0.05": round(agree_ks, 4),
        "max_abs_ks_p_difference": float((df["ks_p"] - df["ev_ks_p"]).abs().max()),
        "evidently_version": "0.4.40",
    }
    (ROOT / "results" / "evidently_check.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"export": export, "evidently": evidently, "compare": compare}[sys.argv[1]]()
