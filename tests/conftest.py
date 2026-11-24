from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftops.config import feature_lists


def synthetic_adult(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A small frame with the real schema; the label depends on age and hours."""
    rng = np.random.default_rng(seed)
    numeric, categorical = feature_lists()
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "education_num": rng.integers(1, 17, n).astype(float),
            "capital_gain": np.where(rng.random(n) < 0.9, 0.0, rng.integers(1, 20000, n)),
            "capital_loss": np.where(rng.random(n) < 0.95, 0.0, rng.integers(1, 3000, n)),
            "hours_per_week": rng.integers(10, 80, n).astype(float),
        }
    )
    choices = {
        "workclass": ["Private", "Self-emp", "State-gov", np.nan],
        "education": ["Bachelors", "HS-grad", "Masters"],
        "marital_status": ["Married", "Never-married", "Divorced"],
        "occupation": ["Sales", "Tech", "Craft", np.nan],
        "relationship": ["Husband", "Wife", "Own-child"],
        "race": ["White", "Black", "Other"],
        "sex": ["Male", "Female"],
        "native_country": ["United-States", "India", np.nan],
    }
    for col in categorical:
        df[col] = pd.Series(rng.choice(np.array(choices[col], dtype=object), n), dtype=object)
    score = 0.04 * (df["age"] - 40) + 0.05 * (df["hours_per_week"] - 40)
    df["income"] = (score + rng.normal(0, 1, n) > 0.8).astype(int)
    return df[numeric + categorical + ["income"]]


@pytest.fixture
def adult_df() -> pd.DataFrame:
    return synthetic_adult()
