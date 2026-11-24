"""Parquet helpers that keep categorical missing values as ``np.nan``.

Parquet round-trips missing strings as ``None``. scikit-learn's SimpleImputer treats
``None`` and ``np.nan`` differently and fails on an all-None column, so every frame read
through here gets ``np.nan`` and ``object`` dtype for categorical columns.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from driftops.config import feature_lists


def normalise_categoricals(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    if columns is None:
        _, columns = feature_lists()
    out = df.copy()
    for col in columns:
        if col in out.columns:
            series = out[col].astype(object)
            out[col] = series.where(series.notna(), np.nan)
    return out


def write_frame(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_frame(path: Path) -> pd.DataFrame:
    return normalise_categoricals(pd.read_parquet(path))


def write_json(obj: Any, path: Path) -> Path:
    """Write JSON with LF line endings on every OS, so DVC hashes match across machines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, default=_json_default) + "\n")
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Cannot serialise {type(obj).__name__}")
