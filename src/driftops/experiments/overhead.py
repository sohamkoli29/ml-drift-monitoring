"""Monitoring overhead: how long one 1,000-row window takes to analyse, per detector and
in total (detectors + severity + explanation + explainer data), next to the time the
model needs to score the same 1,000 rows.

Usage: python -m driftops.experiments.overhead
"""

from __future__ import annotations

import os
import platform
import time

import pandas as pd

from driftops.config import ROOT, SPLITS_DIR, all_features
from driftops.data.io import read_frame
from driftops.drift.analysis import analyse_window
from driftops.drift.detectors import default_detectors
from driftops.drift.explainer_data import window_payloads
from driftops.simulator.offline import load_champion
from driftops.simulator.stream import shuffled_windows

RESULTS = ROOT / "results"


def timed(fn, repeats: int) -> list[float]:
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        out.append((time.perf_counter() - start) * 1000)
    return out


def main(n_windows: int = 30) -> None:
    reference = read_frame(SPLITS_DIR / "reference.parquet")
    pool = read_frame(SPLITS_DIR / "production.parquet")
    model = load_champion("1")
    dets = default_detectors()
    for d in dets:  # warm the reference caches, as the running monitor would
        d.score(reference, pool.head(1000))
    windows = list(shuffled_windows(pool, 300, 1000))[:n_windows]
    rows = []
    for w in windows:
        rec = {}
        for d in dets:
            rec[f"{d.name}_ms"] = timed(lambda d=d, w=w: d.score(reference, w), 1)[0]
        rec["analysis_ms"] = timed(lambda w=w: analyse_window(reference, w, dets), 1)[0]
        rec["explainer_data_ms"] = timed(lambda w=w: window_payloads(reference, w, dets), 1)[0]
        rec["model_scoring_ms"] = timed(lambda w=w: model.predict_proba(w[all_features()]), 1)[0]
        rows.append(rec)
    df = pd.DataFrame(rows)
    summary = pd.DataFrame(
        {"mean_ms": df.mean(), "std_ms": df.std(ddof=1), "p95_ms": df.quantile(0.95)}
    ).reset_index(names="step")
    summary["per_row_ms"] = summary["mean_ms"] / 1000
    summary["machine"] = f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs"
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "overhead.csv", index=False, lineterminator="\n")
    print(summary.round(3).to_string(index=False))
    total = df["analysis_ms"].mean() + df["explainer_data_ms"].mean()
    print(
        f"monitor work per window: {total:.0f} ms = {total / 1000:.3f} ms per row, "
        f"done once per 1,000 predictions off the request path"
    )


if __name__ == "__main__":
    main()
