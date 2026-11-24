from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from driftops.drift.analysis import (
    analyse_window,
    describe_change,
    detector_severity,
    explanation_scores,
)
from driftops.drift.calibrate import calibrate, false_alarm_rates
from driftops.drift.detectors import (
    FeatureScore,
    KSDetector,
    PSIDetector,
    WassersteinDetector,
    psi_value,
)
from driftops.drift.explainer_data import feature_payload, ks_payload, wasserstein_payload
from driftops.simulator.stream import n_windows, shuffled_windows
from tests.conftest import synthetic_adult

NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]


def detectors():
    return [
        PSIDetector(),
        KSDetector(alpha=0.01),
        WassersteinDetector(thresholds=dict.fromkeys(NUMERIC, 0.1)),
    ]


# ---- known answers --------------------------------------------------------------------
def test_psi_known_answer():
    value, terms = psi_value(np.array([0.5, 0.5]), np.array([0.25, 0.75]))
    expected = -0.25 * math.log(0.5) + 0.25 * math.log(1.5)
    assert value == pytest.approx(expected) == pytest.approx(0.27465, abs=1e-5)
    assert terms.sum() == pytest.approx(value)


def test_psi_is_symmetric_kl():
    p, q = np.array([0.2, 0.3, 0.5]), np.array([0.4, 0.4, 0.2])
    kl = lambda a, b: float(np.sum(a * np.log(a / b)))  # noqa: E731
    assert psi_value(p, q)[0] == pytest.approx(kl(q, p) + kl(p, q))


def test_psi_clips_empty_bins():
    value, _ = psi_value(np.array([0.5, 0.5, 0.0]), np.array([0.5, 0.5, 0.0]))
    assert value == 0.0
    value, terms = psi_value(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert np.isfinite(value) and value == pytest.approx(2 * (1 - 1e-4) * math.log(1e4))


def _normal_frames(shift: float, n_ref=20000, n_cur=5000, seed=0):
    rng = np.random.default_rng(seed)
    ref = synthetic_adult(n_ref, seed)
    cur = synthetic_adult(n_cur, seed + 1)
    ref["age"] = rng.normal(40, 10, n_ref)
    cur["age"] = rng.normal(40 + shift * 10, 10, n_cur)
    return ref, cur


def test_ks_known_answer_for_one_std_shift():
    ref, cur = _normal_frames(shift=1.0)
    s = KSDetector(alpha=0.01).score(ref, cur)["age"]
    # D for N(0,1) vs N(1,1) is Phi(0.5) - Phi(-0.5) = 0.3829
    assert s.score == pytest.approx(0.3829, abs=0.02)
    assert s.flagged and s.p_value < 1e-10


def test_ks_and_wasserstein_quiet_without_drift():
    ref, cur = _normal_frames(shift=0.0)
    assert KSDetector(alpha=0.01).score(ref, cur)["age"].score < 0.03
    w = WassersteinDetector(thresholds={"age": 0.1}).score(ref, cur)["age"]
    assert w.score < 0.05 and not w.flagged


def test_wasserstein_known_answer_is_shift_in_reference_std():
    ref, cur = _normal_frames(shift=0.5)
    w = WassersteinDetector(thresholds={"age": 0.1}).score(ref, cur)["age"]
    assert w.score == pytest.approx(0.5, abs=0.04)
    assert w.flagged


def test_numeric_detectors_ignore_categoricals_and_psi_sees_them():
    ref = synthetic_adult(3000, 0)
    cur = synthetic_adult(1000, 1)
    cur["occupation"] = "Brand-new-job"
    psi = PSIDetector().score(ref, cur)
    assert psi["occupation"].flagged and psi["occupation"].score > 1
    assert "occupation" not in KSDetector(alpha=0.01).score(ref, cur)
    assert "occupation" not in WassersteinDetector(thresholds={}).score(ref, cur)


def test_reference_preparation_is_cached():
    det = PSIDetector()
    ref = synthetic_adult(1000, 0)
    det.score(ref, synthetic_adult(500, 1))
    first = det._prep
    det.score(ref, synthetic_adult(500, 2))
    assert det._prep is first


# ---- severity and agreement -----------------------------------------------------------
def _scores(values: dict[str, float], flag: float) -> dict[str, FeatureScore]:
    return {f: FeatureScore(v, v >= flag) for f, v in values.items()}


def test_severity_rules():
    feats = [f"f{i}" for i in range(13)]
    quiet = _scores(dict.fromkeys(feats, 0.01), 0.10)
    assert detector_severity("psi", quiet)["level"] == "none"
    one_medium = _scores({**dict.fromkeys(feats, 0.01), "f0": 0.15}, 0.10)
    assert detector_severity("psi", one_medium)["level"] == "medium"
    one_high = _scores({**dict.fromkeys(feats, 0.01), "f0": 0.30}, 0.10)
    assert detector_severity("psi", one_high)["level"] == "high"
    many = _scores({f: (0.12 if i < 6 else 0.0) for i, f in enumerate(feats)}, 0.10)
    assert detector_severity("psi", many)["level"] == "high"  # 6/13 >= 0.40
    ks_one = {f"n{i}": FeatureScore(0.1, i == 0) for i in range(5)}
    assert detector_severity("ks", ks_one)["level"] == "medium"  # 1/5 = 0.2
    ks_two = {f"n{i}": FeatureScore(0.1, i < 2) for i in range(5)}
    assert detector_severity("ks", ks_two)["level"] == "high"  # 2/5 = 0.4


def test_analyse_window_numeric_drift_has_three_agreeing():
    ref, cur = _normal_frames(shift=1.0, n_cur=1000)
    result = analyse_window(ref, cur, detectors())
    assert result["severity"] in ("medium", "high")
    assert result["n_agreeing"] == 3 and result["n_applicable"] == 3
    assert result["top_features"][0]["feature"] == "age"
    assert "Average age rose" in result["top_features"][0]["text"]


def test_analyse_window_categorical_only_drift_has_one_applicable_detector():
    ref = synthetic_adult(5000, 0)
    cur = synthetic_adult(1000, 1)
    cur["relationship"] = "Wife"
    result = analyse_window(ref, cur, detectors())
    assert "relationship" in result["flagged_features"]
    assert "psi" in result["agreeing"]
    if result["n_applicable"] == 1:
        assert result["applicable"] == ["psi"]


def test_describe_change_categorical_and_unseen():
    ref = pd.DataFrame({"sex": ["Male"] * 70 + ["Female"] * 30})
    cur = pd.DataFrame({"sex": ["Male"] * 30 + ["Female"] * 70})
    text = describe_change("sex", ref, cur)["text"]
    assert "went from" in text and ("70.0%" in text or "30.0%" in text)
    cur2 = pd.DataFrame({"sex": ["Male"] * 80 + ["Robot"] * 20})
    assert "never seen in training" in describe_change("sex", ref, cur2)["text"]


def test_explanation_scores():
    assert explanation_scores(["a", "b", "c"], ["a", "x"]) == {
        "precision_at_k": pytest.approx(1 / 3),
        "recall_at_k": 0.5,
    }
    assert explanation_scores(["a"], []) == {"precision_at_k": None, "recall_at_k": None}


# ---- explainer payloads ---------------------------------------------------------------
def test_explainer_payloads_match_detector_numbers_and_stay_small():
    ref, cur = _normal_frames(shift=0.7, n_cur=1000)
    dets = detectors()
    payload = feature_payload("age", ref, cur, dets)
    ks_score = dets[1].score(ref, cur)["age"]
    w_score = dets[2].score(ref, cur)["age"]
    psi_score = dets[0].score(ref, cur)["age"]
    assert payload["ks"]["d"] == pytest.approx(ks_score.score, abs=1e-5)
    assert payload["wasserstein"]["value"] == pytest.approx(w_score.score, abs=1e-4)
    assert payload["psi"]["value"] == pytest.approx(psi_score.score, abs=1e-5)
    assert sum(payload["psi"]["terms"]) == pytest.approx(payload["psi"]["value"], abs=1e-4)
    assert len(payload["ks"]["x"]) <= 101
    assert len(payload["wasserstein"]["grid"]) == 100
    assert len(payload["wasserstein"]["moves"]) == 20
    gap = abs(payload["ks"]["current_at_d"] - payload["ks"]["reference_at_d"])
    assert gap == pytest.approx(payload["ks"]["d"], abs=1e-3)


def test_categorical_payload_has_other_bin_and_no_ks():
    ref = synthetic_adult(2000, 0)
    cur = synthetic_adult(500, 1)
    payload = feature_payload("workclass", ref, cur, detectors())
    assert payload["psi"]["labels"][-1] == "__OTHER__"
    assert payload["ks"] is None and "categorical" in payload["not_applicable_reason"]


def test_ks_payload_on_discrete_values():
    ref = np.repeat(np.arange(1, 17, dtype=float), 100)
    cur = np.repeat(np.arange(5, 17, dtype=float), 50)
    out = ks_payload(ref, cur, 0.01)
    assert out["flagged"] and 0 < out["d"] <= 1
    w = wasserstein_payload(ref, cur, 0.1)
    assert w["value"] > 0.1 and w["flagged"]


# ---- windows and calibration ----------------------------------------------------------
def test_shuffled_windows_are_deterministic_and_full_size():
    pool = synthetic_adult(2500, 0)
    a = list(shuffled_windows(pool, 3, 1000))
    b = list(shuffled_windows(pool, 3, 1000))
    assert len(a) == n_windows(pool, 1000) == 2
    assert all(len(w) == 1000 for w in a)
    pd.testing.assert_frame_equal(a[0], b[0])


def test_calibration_hits_target_on_synthetic_rows():
    rng = np.random.default_rng(0)
    rows = [
        {
            "psi": dict.fromkeys(NUMERIC, 0.01),
            "ks_p": {f: float(rng.uniform()) for f in NUMERIC},
            "ws": {f: float(rng.gamma(2, 0.02)) for f in NUMERIC},
        }
        for _ in range(2000)
    ]
    out = calibrate(rows, 0.05, 0.05, NUMERIC)
    assert out["ks_alpha"] < 0.05 / 2  # stricter than the default for 5 features
    rates = false_alarm_rates(rows, out["ks_alpha"], out["wasserstein"], 0.10)
    assert rates["ks"]["any_feature_flagged"] == pytest.approx(0.05, abs=0.01)
    assert rates["wasserstein"]["any_feature_flagged"] == pytest.approx(0.05, abs=0.015)
    assert rates["psi"]["any_feature_flagged"] == 0.0
