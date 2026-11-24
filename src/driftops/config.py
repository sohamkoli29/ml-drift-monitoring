"""Project paths and parameters.

Everything ML-related comes from ``params.yaml``; anything that differs between a laptop
and Docker (paths, service URLs) comes from environment variables.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Repo root. Docker sets DRIFTOPS_ROOT because the package is installed elsewhere."""
    env = os.environ.get("DRIFTOPS_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2]


ROOT = project_root()
DATA_DIR = Path(os.environ.get("DRIFTOPS_DATA_DIR", ROOT / "data"))
RAW_PATH = DATA_DIR / "raw" / "adult.parquet"
SPLITS_DIR = DATA_DIR / "splits"
STATE_DIR = Path(os.environ.get("DRIFTOPS_STATE_DIR", ROOT / "state"))
CONFIG_DIR = ROOT / "config"


@lru_cache(maxsize=1)
def params() -> dict[str, Any]:
    path = Path(os.environ.get("DRIFTOPS_PARAMS", ROOT / "params.yaml"))
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def feature_lists() -> tuple[list[str], list[str]]:
    data = params()["data"]
    return list(data["numeric"]), list(data["categorical"])


def all_features() -> list[str]:
    numeric, categorical = feature_lists()
    return numeric + categorical


def target_name() -> str:
    return params()["data"]["target"]
