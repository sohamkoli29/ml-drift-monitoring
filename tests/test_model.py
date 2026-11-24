from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftops.config import all_features
from driftops.drift.binning import MISSING, OTHER, categorical_bins, numeric_bins
from driftops.model.pipeline import build_pipeline, make_classifier
from driftops.model.profile import build_profile
from driftops.model.registry import CHALLENGER, CHAMPION, PREVIOUS, promote, rollback
from driftops.model.train import evaluate


class FakeRegistry:
    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}

    def resolve(self, alias):
        return self.aliases.get(alias)

    def set_alias(self, alias, version):
        assert isinstance(version, str), "MLflow aliases need string versions"
        self.aliases[alias] = version

    def delete_alias(self, alias):
        self.aliases.pop(alias, None)

    def load(self, version):
        return version

    def versions(self):
        return []


def test_zero_heavy_numeric_collapses_to_two_bins():
    values = pd.Series([0.0] * 920 + list(np.linspace(100, 9000, 80)))
    bins = numeric_bins(values, 10)
    assert bins.edges == [0.0]
    assert bins.n_bins == 2
    shares = bins.shares(values)
    assert shares.round(2).tolist() == [0.92, 0.08]


def test_numeric_bins_are_right_closed_and_shares_sum_to_one():
    values = pd.Series(np.arange(1, 101, dtype=float))
    bins = numeric_bins(values, 10)
    assert bins.n_bins == 10
    assert bins.assign([bins.edges[0]])[0] == 0  # value equal to an edge goes left
    assert bins.shares(values).sum() == pytest.approx(1.0)
    assert len(bins.labels()) == bins.n_bins


def test_categorical_bins_have_missing_and_other():
    bins = categorical_bins(pd.Series(["a", "b", np.nan, "a"], dtype=object))
    assert bins.labels_all == ["__MISSING__", "a", "b", "__OTHER__"]
    shares = bins.shares(pd.Series(["a", "zzz", np.nan, None], dtype=object))
    assert dict(zip(bins.labels_all, shares, strict=True)) == {
        MISSING: 0.5,
        "a": 0.25,
        "b": 0.0,
        OTHER: 0.25,
    }


def test_profile_has_every_feature(adult_df):
    profile = build_profile(adult_df)
    assert profile["rows"] == len(adult_df)
    assert set(profile["numeric"]) | set(profile["categorical"]) == set(all_features())
    for entry in profile["numeric"].values():
        assert len(entry["shares"]) == len(entry["edges"]) + 1
        assert sum(entry["shares"]) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "gradient_boosting"])
def test_pipeline_fits_with_all_missing_column_and_unknown_category(adult_df, name):
    df = adult_df.copy()
    df["occupation"] = pd.Series([np.nan] * len(df), dtype=object)
    pipe = build_pipeline(name, seed=0)
    x, y = df[all_features()], df["income"].to_numpy()
    pipe.fit(x, y, clf__sample_weight=np.ones(len(y)))
    new = x.head(5).copy()
    new["workclass"] = "Never-seen-before"
    proba = pipe.predict_proba(new)[:, 1]
    assert proba.shape == (5,) and np.all((proba >= 0) & (proba <= 1))
    metrics = evaluate(pipe, x, y)
    assert 0 <= metrics["f1"] <= 1


def test_unknown_classifier_message():
    with pytest.raises(ValueError, match="Choose one of"):
        make_classifier("svm", 0)


def test_promote_and_rollback_move_aliases():
    reg = FakeRegistry()
    reg.set_alias(CHAMPION, "1")
    old = promote(reg, "2")
    assert old == "1"
    assert reg.aliases == {CHAMPION: "2", PREVIOUS: "1"}
    back = rollback(reg)
    assert back == "1"
    assert reg.aliases == {CHAMPION: "1", CHALLENGER: "2"}
    with pytest.raises(RuntimeError, match="No previous model"):
        rollback(reg)
