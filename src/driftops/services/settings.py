"""Runtime settings shared by the services. Docker sets these through environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from driftops.config import STATE_DIR, params


@dataclass(frozen=True)
class Settings:
    predictions_db: Path
    control_db: Path
    reference_dir: Path
    inference_url: str
    model_name: str
    monitor_interval: float
    retrain_interval: float


def settings() -> Settings:
    env = os.environ.get
    return Settings(
        predictions_db=Path(env("PREDICTIONS_DB", str(STATE_DIR / "predictions.db"))),
        control_db=Path(env("CONTROL_DB", str(STATE_DIR / "control.db"))),
        reference_dir=Path(env("REFERENCE_DIR", str(STATE_DIR / "references"))),
        inference_url=env("INFERENCE_URL", "http://localhost:8001"),
        model_name=env("MODEL_NAME", params()["model"]["registered_name"]),
        monitor_interval=float(env("MONITOR_INTERVAL", "2")),
        retrain_interval=float(env("RETRAIN_INTERVAL", "2")),
    )
