"""Run a scenario offline (no API, no workers): analyse every window and score the model.

Usage:
  python -m driftops.simulator.offline sudden_strong --seed 200
  python -m driftops.simulator.offline --all --seeds 200 201 --no-model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from driftops.config import ROOT, SPLITS_DIR, all_features, params
from driftops.data.io import read_frame
from driftops.drift.analysis import analyse_window, explanation_scores
from driftops.drift.detectors import default_detectors
from driftops.simulator.runner import generate
from driftops.simulator.scenarios import Scenario, available, load

OUT_DIR = ROOT / "results" / "raw" / "offline"


def run(
    scenario: Scenario,
    seed: int,
    reference: pd.DataFrame,
    pool: pd.DataFrame,
    model: Any | None = None,
    detectors: list | None = None,
) -> list[dict[str, Any]]:
    detectors = detectors or default_detectors()
    size = params()["monitor"]["window_size"]
    rows = []
    for window, truth in generate(scenario, reference, pool, seed, size):
        result = analyse_window(reference, window, detectors)
        top = [t["feature"] for t in result["top_features"]]
        row = {
            "scenario": scenario.name,
            "seed": seed,
            **truth.as_dict(),
            "severity": result["severity"],
            "levels": {n: d["level"] for n, d in result["detectors"].items()},
            "agreeing": result["agreeing"],
            "applicable": result["applicable"],
            "top_features": top,
            **explanation_scores(top, truth.shifted_features),
        }
        if model is not None:
            pred = model.predict_proba(window[all_features()])[:, 1] >= 0.5
            row["f1"] = float(f1_score(window["income"], pred))
        rows.append(row)
    return rows


def write(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def print_table(rows: list[dict[str, Any]]) -> None:
    mark = {"none": ".", "medium": "m", "high": "H"}
    print(f"{'win':>3} {'drift':>5} {'psi':>3} {'ks':>3} {'ws':>3}  agree  f1     top features")
    for r in rows:
        lv = r["levels"]
        f1 = f"{r['f1']:.3f}" if "f1" in r else "  -  "
        print(
            f"{r['window']:>3} {r['intensity']:>5.2f} {mark[lv['psi']]:>3} {mark[lv['ks']]:>3} "
            f"{mark[lv['wasserstein']]:>3}  {len(r['agreeing'])}/{len(r['applicable']) or '-'}"
            f"    {f1}  {', '.join(r['top_features'])}"
        )


def load_champion(version: str | None = None) -> Any | None:
    """Load a registered model: the given version, or whatever is champion now."""
    try:
        from driftops.model.registry import CHAMPION, MlflowRegistry

        reg = MlflowRegistry(params()["model"]["registered_name"])
        version = version or reg.resolve(CHAMPION)
        return reg.load(version) if version else None
    except Exception as exc:  # no registry yet
        print(f"(no model: {exc})")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", help=f"one of: {', '.join(available())}")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--strength", type=float)
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--version", help="model version to score (default: current champion)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not args.all and not args.scenario:
        parser.error("name a scenario or pass --all")

    reference = read_frame(SPLITS_DIR / "reference.parquet")
    pool = read_frame(SPLITS_DIR / "production.parquet")
    model = None if args.no_model else load_champion(args.version)
    detectors = default_detectors()
    names = available() if args.all else [args.scenario]
    for name in names:
        sc = load(name, args.strength)
        for seed in args.seeds or [args.seed]:
            rows = run(sc, seed, reference, pool, model, detectors)
            path = write(rows, OUT_DIR / f"{sc.name}_seed{seed}.jsonl")
            if not args.quiet:
                print(f"\n== {sc.name} seed {seed} (onset {sc.onset}) -> {path.name}")
                print_table(rows)
            if "f1" in rows[0]:
                before = np.mean([r["f1"] for r in rows if not r["drift_active"]] or [np.nan])
                during = np.mean([r["f1"] for r in rows if r["drift_active"]] or [np.nan])
                print(f"   F1 before onset {before:.3f}  during drift {during:.3f}")


if __name__ == "__main__":
    main()
