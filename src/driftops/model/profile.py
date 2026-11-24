"""Reference profile: the summary of the reference data the monitor compares against.

Usage: python -m driftops.model.profile  (writes data/profile/reference_profile.json)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from driftops.config import DATA_DIR, SPLITS_DIR, feature_lists, params, target_name
from driftops.data.io import read_frame
from driftops.drift.binning import categorical_bins, numeric_bins

PROFILE_PATH = DATA_DIR / "profile" / "reference_profile.json"


def build_profile(df: pd.DataFrame, n_bins: int | None = None) -> dict[str, Any]:
    n_bins = n_bins or params()["detectors"]["psi"]["bins"]
    numeric, categorical = feature_lists()
    out: dict[str, Any] = {"rows": len(df), "numeric": {}, "categorical": {}}
    if target_name() in df.columns:
        out["positive_rate"] = round(float(df[target_name()].mean()), 4)
    for col in numeric:
        values = df[col].astype(float)
        bins = numeric_bins(values, n_bins)
        out["numeric"][col] = {
            "edges": bins.edges,
            "shares": [round(float(s), 6) for s in bins.shares(values)],
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
            "missing_share": float(values.isna().mean()),
        }
    for col in categorical:
        bins = categorical_bins(df[col])
        out["categorical"][col] = {
            "categories": bins.labels_all,
            "shares": [round(float(s), 6) for s in bins.shares(df[col])],
            "missing_share": float(df[col].isna().mean()),
        }
    return out


def write_profile(profile: dict[str, Any], path: Path = PROFILE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, default=_json_default) + "\n")
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Cannot serialise {type(obj).__name__}")


def main() -> None:
    profile = build_profile(read_frame(SPLITS_DIR / "reference.parquet"))
    path = write_profile(profile)
    bins = {c: len(v["shares"]) for c, v in profile["numeric"].items()}
    print(f"wrote {path} rows={profile['rows']} numeric bins={bins}")


if __name__ == "__main__":
    main()
