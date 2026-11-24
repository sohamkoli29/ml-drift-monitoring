"""Stratified 40/40/20 split: reference (train + drift reference), production pool, holdout.

Usage: python -m driftops.data.splits
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from driftops.config import RAW_PATH, SPLITS_DIR, params, target_name
from driftops.data.io import read_frame, write_frame

SPLIT_NAMES = ("reference", "production", "holdout")


def make_splits(
    df: pd.DataFrame, seed: int, fractions: dict[str, float]
) -> dict[str, pd.DataFrame]:
    total = sum(fractions[name] for name in SPLIT_NAMES)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1, got {total}")
    y = df[target_name()]
    rest, holdout = train_test_split(
        df, test_size=fractions["holdout"], stratify=y, random_state=seed
    )
    ref_share = fractions["reference"] / (fractions["reference"] + fractions["production"])
    reference, production = train_test_split(
        rest, train_size=ref_share, stratify=rest[target_name()], random_state=seed
    )
    return {
        "reference": reference.sort_index(),
        "production": production.sort_index(),
        "holdout": holdout.sort_index(),
    }


def _digest(df: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()[:16]


def main() -> None:
    cfg = params()
    df = read_frame(RAW_PATH)
    df.insert(0, "row_id", range(len(df)))
    df = df.set_index("row_id", drop=False)
    parts = make_splits(df, cfg["seed"], cfg["splits"])
    manifest = {"seed": cfg["seed"], "splits": {}}
    for name, part in parts.items():
        write_frame(part.reset_index(drop=True), SPLITS_DIR / f"{name}.parquet")
        manifest["splits"][name] = {
            "rows": len(part),
            "positive_rate": round(float(part[target_name()].mean()), 4),
            "digest": _digest(part),
        }
    (SPLITS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
