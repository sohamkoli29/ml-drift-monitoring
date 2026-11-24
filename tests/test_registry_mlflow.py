"""Integration test against a throwaway SQLite-backed MLflow registry."""

from __future__ import annotations

import pytest

from driftops.config import all_features
from driftops.model.profile import build_profile
from driftops.model.registry import CHAMPION, MlflowRegistry, promote
from driftops.model.train import fit, log_and_register


@pytest.fixture
def mlflow_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    monkeypatch.chdir(tmp_path)  # any stray ./mlruns lands in tmp
    return tmp_path


def test_register_alias_and_load_by_version(mlflow_env, adult_df):
    x, y = adult_df[all_features()], adult_df["income"].to_numpy()
    pipe = fit("logistic_regression", x, y, seed=0)
    profile = build_profile(adult_df)
    tags = {"role": "test", "algorithm": "LogisticRegression"}
    v1, _ = log_and_register(pipe, x.head(20), {"a": 1}, {"f1": 0.5}, profile, tags)
    v2, _ = log_and_register(pipe, x.head(20), {"a": 2}, {"f1": 0.6}, profile, tags)
    assert (v1, v2) == ("1", "2")

    reg = MlflowRegistry("adult-income")
    reg.set_alias(CHAMPION, v1)
    assert reg.resolve(CHAMPION) == "1"
    promote(reg, v2)
    assert reg.resolve(CHAMPION) == "2" and reg.resolve("previous") == "1"
    loaded = reg.load(reg.resolve(CHAMPION))
    assert loaded.predict_proba(x.head(3)).shape == (3, 2)
    info = {v.version: v for v in reg.versions()}
    assert "champion" in info["2"].aliases and info["2"].tags["role"] == "test"
