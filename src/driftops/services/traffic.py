"""Send simulated traffic through the inference API, one window at a time.

Each window is posted as one batch; its ground truth (from the simulator) is stored in
the control DB keyed by the batch's first log id, where the monitor picks it up. In
simulation the true labels are sent straight away; in real life they arrive later.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from driftops.config import all_features
from driftops.store.control import ControlStore


def to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    feats = frame[all_features()].astype(object)
    feats = feats.where(feats.notna(), None)
    return [
        {k: (float(v) if isinstance(v, np.floating | np.integer) else v) for k, v in r.items()}
        for r in feats.to_dict("records")
    ]


def send_window(
    api,
    control: ControlStore,
    window: pd.DataFrame,
    truth: dict[str, Any] | None = None,
    source: str = "sim",
    send_labels: bool = True,
) -> dict[str, Any]:
    result = api.predict_batch(to_records(window), source=source)
    first = int(result["first_log_id"])
    if truth is not None:
        control.set(f"truth.{first}", truth)
    if send_labels and "income" in window:
        api.labels(first, window["income"].astype(int).tolist())
    return result


def main() -> None:
    """Replay a scenario through a running API: python -m driftops.services.traffic NAME"""
    import argparse
    import time

    from driftops.config import SPLITS_DIR, params
    from driftops.data.io import read_frame
    from driftops.services.api_client import InferenceClient
    from driftops.services.settings import settings
    from driftops.simulator.runner import generate
    from driftops.simulator.scenarios import load

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between windows")
    parser.add_argument("--windows", type=int)
    args = parser.parse_args()
    s = settings()
    api = InferenceClient(s.inference_url, timeout=120)
    control = ControlStore(s.control_db)
    reference = read_frame(SPLITS_DIR / "reference.parquet")
    pool = read_frame(SPLITS_DIR / "production.parquet")
    size = params()["monitor"]["window_size"]
    sc = load(args.scenario)
    for window, truth in generate(sc, reference, pool, args.seed, size, args.windows):
        out = send_window(api, control, window, truth.as_dict())
        print(
            f"window {truth.window}: intensity {truth.intensity:.2f} first_log_id "
            f"{out['first_log_id']} served by v{out['model_version']}"
        )
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
