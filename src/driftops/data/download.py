"""Download UCI Adult (OpenML "adult" v2) into data/raw/adult.parquet.

Usage: python -m driftops.data.download [--source auto|openml|mirror]
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import urllib.request

import numpy as np
import pandas as pd

from driftops.config import RAW_PATH, params
from driftops.data.io import write_frame

log = logging.getLogger(__name__)

MIRROR_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]


def _snake(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Snake-case columns, turn '?' into NaN, map the target to 0/1, drop unused columns."""
    cfg = params()["data"]
    out = df.rename(columns={c: _snake(c) for c in df.columns})
    out = out.rename(columns={"class": "income"})
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "category":
            out[col] = (
                out[col]
                .astype(object)
                .map(
                    lambda v: np.nan
                    if v is None or (isinstance(v, str) and v.strip() in {"?", ""})
                    else (v.strip() if isinstance(v, str) else v)
                )
            )
    label = out["income"].astype(str).str.strip().str.rstrip(".")
    out["income"] = (label == cfg["positive_label"]).astype(int)
    out = out.drop(columns=[c for c in cfg["drop"] if c in out.columns])
    for col in cfg["numeric"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    keep = cfg["numeric"] + cfg["categorical"] + ["income"]
    return out[keep].reset_index(drop=True)


def from_openml() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    cfg = params()["data"]
    bunch = fetch_openml(
        cfg["openml_name"], version=cfg["openml_version"], as_frame=True, parser="auto"
    )
    frame = bunch.frame.copy()
    return frame


def from_mirror() -> pd.DataFrame:
    url = params()["data"]["fallback_url"]
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https URL
        text = resp.read().decode("utf-8")
    return pd.read_csv(io.StringIO(text), header=None, names=MIRROR_COLUMNS, skipinitialspace=True)


def validate(df: pd.DataFrame) -> None:
    expected = params()["data"]["expected_rows"]
    if len(df) != expected:
        raise ValueError(f"Expected {expected} rows, got {len(df)}. The download is incomplete.")
    rate = df["income"].mean()
    if not 0.22 < rate < 0.26:
        raise ValueError(f"Positive rate {rate:.3f} is outside 0.22-0.26; the labels look wrong.")


def download(source: str = "auto") -> pd.DataFrame:
    raw = None
    if source in {"auto", "openml"}:
        try:
            raw = from_openml()
            log.info("Loaded Adult from OpenML")
        except Exception as exc:  # network, proxy, OpenML outage
            if source == "openml":
                raise
            log.warning("OpenML failed (%s); using the mirror copy", exc)
    if raw is None:
        raw = from_mirror()
        log.info("Loaded Adult from the mirror")
    df = tidy(raw)
    validate(df)
    write_frame(df, RAW_PATH)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=os.environ.get("DRIFTOPS_DATA_SOURCE", "auto"),
        choices=["auto", "openml", "mirror"],
    )
    args = parser.parse_args()
    df = download(args.source)
    print(f"wrote {RAW_PATH} rows={len(df)} positive_rate={df['income'].mean():.4f}")


if __name__ == "__main__":
    main()
