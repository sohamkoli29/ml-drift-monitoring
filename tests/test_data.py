from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftops.data.download import MIRROR_COLUMNS, tidy, validate
from driftops.data.io import read_frame, write_frame
from driftops.data.splits import make_splits


def _mirror_rows(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rows.append(
            [
                int(rng.integers(17, 90)),
                "?" if i % 17 == 0 else rng.choice(["Private", "State-gov"]),
                12345,
                "Bachelors",
                13,
                "Never-married",
                "?" if i % 13 == 0 else "Adm-clerical",
                "Not-in-family",
                "White",
                rng.choice(["Male", "Female"]),
                0,
                0,
                40,
                "United-States",
                ">50K." if i % 4 == 0 else "<=50K",
            ]
        )
    return pd.DataFrame(rows, columns=MIRROR_COLUMNS)


def test_tidy_maps_target_missing_and_drops_fnlwgt():
    df = tidy(_mirror_rows(40))
    assert "fnlwgt" not in df.columns
    assert list(df.columns[-1:]) == ["income"]
    assert len(df.columns) == 14  # 13 features + target
    assert df["income"].sum() == 10  # every 4th row, trailing '.' stripped
    assert df["workclass"].isna().sum() == 3
    assert df["age"].dtype == float


def test_validate_rejects_wrong_row_count():
    with pytest.raises(ValueError, match="rows"):
        validate(tidy(_mirror_rows(40)))


def test_parquet_roundtrip_keeps_nan_not_none(tmp_path):
    df = tidy(_mirror_rows(30))
    df["occupation"] = np.nan  # an all-missing column is the case that broke the imputer
    path = tmp_path / "x.parquet"
    write_frame(df, path)
    back = read_frame(path)
    assert back["occupation"].dtype == object
    assert all(isinstance(v, float) and np.isnan(v) for v in back["occupation"])
    assert not any(v is None for v in back["workclass"])


def test_splits_are_stratified_disjoint_and_deterministic():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=5000), "income": (rng.random(5000) < 0.24).astype(int)})
    fractions = {"reference": 0.4, "production": 0.4, "holdout": 0.2}
    a = make_splits(df, 42, fractions)
    b = make_splits(df, 42, fractions)
    sizes = {k: len(v) for k, v in a.items()}
    assert sizes == {"reference": 2000, "production": 2000, "holdout": 1000}
    idx = [set(v.index) for v in a.values()]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    rates = [v["income"].mean() for v in a.values()]
    assert max(rates) - min(rates) < 0.005
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_splits_reject_bad_fractions():
    df = pd.DataFrame({"income": [0, 1] * 50})
    with pytest.raises(ValueError):
        make_splits(df, 0, {"reference": 0.5, "production": 0.4, "holdout": 0.2})
