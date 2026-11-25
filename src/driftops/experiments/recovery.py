"""Does retraining help? F1 before drift, under drift and at the end, for three arms:
never retrain, standard recipe (5,000 older rows, recent x5) and strong recipe (2,000
older rows, recent x15), on each drift scenario and seed 200-204.

"Under drift" averages every window after onset; "end" averages the last 8 windows,
which is where a retrained model has had time to take over. Windows 20-24 reuse
reshuffled rows from the same pool.

Usage: python -m driftops.experiments.recovery
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from driftops.config import ROOT, SPLITS_DIR, params
from driftops.data.io import read_frame
from driftops.experiments.loop import run_loop
from driftops.simulator.offline import load_champion
from driftops.simulator.runner import generate
from driftops.simulator.scenarios import load

RESULTS = ROOT / "results"
SCENARIOS = ["sudden_concept_strong", "sudden_concept_weak", "sudden_strong"]
ARMS = {"never": (None, False), "standard": ("standard", True), "strong": ("strong", True)}
END_WINDOWS = 8


def one_run(scenario: str, seed: int, arm: str, reference, pool, model) -> dict:
    sc = load(scenario)
    recipe, auto = ARMS[arm]
    size = params()["monitor"]["window_size"]
    stream = ((w, t.as_dict()) for w, t in generate(sc, reference, pool, seed, size))
    with tempfile.TemporaryDirectory() as tmp:
        control, registry = run_loop(stream, reference, model, Path(tmp), recipe, auto)
        wins = control.windows(limit=1000)
        events = control.events(limit=5000)
    f1 = np.array([w["f1"] for w in wins], dtype=float)
    onset = sc.onset  # windows with id > onset are drifted (ids start at 1)
    kinds = [e["type"] for e in events]
    first = lambda t: next((e["window_id"] for e in events if e["type"] == t), None)  # noqa: E731
    return {
        "scenario": scenario,
        "seed": seed,
        "arm": arm,
        "f1_before": float(f1[:onset].mean()),
        "f1_under_drift": float(f1[onset:].mean()),
        "f1_end": float(f1[-END_WINDOWS:].mean()),
        "triggered_window": first("retrain_triggered"),
        "attempts": kinds.count("validation_result"),
        "promotions": kinds.count("promoted"),
        "rollbacks": kinds.count("rolled_back"),
        "kept": kinds.count("kept"),
        "promoted_window": first("promoted"),
        "final_version": registry.resolve("champion"),
        "f1_by_window": " ".join(f"{v:.3f}" for v in f1),
    }


def main() -> None:
    seeds = params()["experiments"]["seeds"]
    reference = read_frame(SPLITS_DIR / "reference.parquet")
    pool = read_frame(SPLITS_DIR / "production.parquet")
    model = load_champion("1")
    rows, start = [], time.time()
    for scenario in SCENARIOS:
        for seed in seeds:
            for arm in ARMS:
                rows.append(one_run(scenario, seed, arm, reference, pool, model))
                r = rows[-1]
                print(
                    f"{scenario:22s} seed {seed} {arm:8s} before {r['f1_before']:.3f} "
                    f"drift {r['f1_under_drift']:.3f} end {r['f1_end']:.3f} "
                    f"promoted {r['promotions']} kept {r['kept']} rolled back {r['rollbacks']}"
                    f"  ({time.time() - start:.0f} s)",
                    flush=True,
                )
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "recovery_runs.csv", index=False, lineterminator="\n")
    agg = (
        df.groupby(["scenario", "arm"], sort=False)
        .agg(
            f1_before_mean=("f1_before", "mean"),
            f1_before_std=("f1_before", "std"),
            f1_under_drift_mean=("f1_under_drift", "mean"),
            f1_under_drift_std=("f1_under_drift", "std"),
            f1_end_mean=("f1_end", "mean"),
            f1_end_std=("f1_end", "std"),
            promotions=("promotions", "sum"),
            rollbacks=("rollbacks", "sum"),
            kept=("kept", "sum"),
            runs=("seed", "count"),
        )
        .reset_index()
    )
    agg.to_csv(RESULTS / "recovery_summary.csv", index=False, lineterminator="\n")
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
