from __future__ import annotations

import pandas as pd
import pytest

from driftops.config import all_features, params
from driftops.experiments.detection import EwmaErrorChart, score, summarise
from driftops.experiments.loop import run_loop
from driftops.experiments.summary import clean, detection_findings, recovery_findings
from driftops.model.train import fit
from driftops.simulator.runner import generate
from driftops.simulator.scenarios import validate
from tests.conftest import synthetic_adult


def windows_frame(alarms, onset=3):
    return pd.DataFrame(
        {
            "window": range(len(alarms)),
            "onset": onset,
            "drift_active": [i >= onset for i in range(len(alarms))],
            "alarm_psi": alarms,
        }
    )


def test_score_counts_early_alarms_as_false_and_measures_delay():
    g = windows_frame([False, True, False, False, False, True, True, True])
    s = score(g, "psi")
    assert s["false_alarm_rate"] == pytest.approx(1 / 3)
    assert s["recall"] == pytest.approx(3 / 5)
    assert s["precision"] == pytest.approx(3 / 4)
    assert s["delay_windows"] == 2 and s["detected"] is True


def test_score_never_detected_and_no_drift_scenario():
    s = score(windows_frame([False] * 6), "psi")
    assert s["delay_windows"] is None and s["detected"] is False and s["recall"] == 0
    quiet = windows_frame([False, True, False], onset=99)
    s = score(quiet, "psi")
    assert s["false_alarm_rate"] == pytest.approx(1 / 3) and s["detected"] is None


def test_summarise_mean_and_std():
    per_seed = pd.DataFrame(
        [
            {
                "scenario": "a",
                "method": "psi",
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "mcc": 1.0,
                "false_alarm_rate": 0.0,
                "delay_windows": d,
                "detected": True,
            }
            for d in (0, 2)
        ]
    )
    row = summarise(per_seed).iloc[0]
    assert row["delay_windows_mean"] == 1 and row["delay_windows_std"] == pytest.approx(1.414, 0.01)
    assert row["detected_seeds"] == 2


def test_ewma_chart_fires_on_sustained_error_rise_only():
    chart = EwmaErrorChart(p0=0.13, n=1000)
    assert not any(chart.update(0.13) for _ in range(10))
    assert not chart.update(0.15)  # one noisy window is smoothed away
    assert any(chart.update(0.20) for _ in range(5))


def test_findings_are_generated_from_numbers():
    det = [
        {
            "scenario": "sudden_concept_weak",
            "method": "psi",
            "delay_windows_mean": None,
            "detected_seeds": 0,
            "seeds": 5,
            "false_alarm_rate_mean": 0.0,
        },
        {
            "scenario": "sudden_concept_weak",
            "method": "ks",
            "delay_windows_mean": 0.4,
            "detected_seeds": 5,
            "seeds": 5,
            "false_alarm_rate_mean": 0.03,
        },
        {
            "scenario": "sudden_concept_weak",
            "method": "vote_2of3",
            "delay_windows_mean": None,
            "detected_seeds": 0,
            "seeds": 5,
            "false_alarm_rate_mean": 0.0,
        },
    ]
    text = " ".join(detection_findings(det))
    assert "PSI never detected sudden concept weak" in text
    assert "2-of-3 vote missed" in text
    rec = [
        {
            "scenario": "sudden_concept_strong",
            "arm": a,
            "f1_before_mean": 0.69,
            "f1_end_mean": v,
            "promotions": p,
            "kept": 0,
            "rollbacks": 0,
        }
        for a, v, p in [("never", 0.60, 0), ("standard", 0.67, 5), ("strong", 0.672, 5)]
    ]
    text = " ".join(recovery_findings(rec))
    assert "0.690 to 0.600" in text and "neither is clearly better" in text
    assert clean({"x": float("nan"), "y": [1.234567]}) == {"x": None, "y": [1.23457]}


def test_in_process_loop_recovers_from_learnable_concept_drift(tmp_path, monkeypatch):
    monkeypatch.setitem(params()["monitor"], "window_size", 500)
    monkeypatch.setitem(params()["policy"], "min_labeled_rows", 1500)
    monkeypatch.setitem(params()["retrain"], "post_check_rows", 500)
    base = synthetic_adult(4000, 0)
    v1 = fit("logistic_regression", base[all_features()], base["income"].to_numpy(), 0)
    sc = validate(
        {
            "kind": "sudden_concept",
            "onset": 3,
            "windows": 12,
            "effects": [{"type": "shift_std", "feature": "age", "amount": 0.8}],
            "label_effects": [
                {
                    "type": "set_label",
                    "value": 1,
                    "rate": 0.9,
                    "when": [{"feature": "sex", "op": "eq", "value": "Female"}],
                }
            ],
        }
    )
    stream = ((w, t.as_dict()) for w, t in generate(sc, base, synthetic_adult(5000, 9), 1, 500))
    control, registry = run_loop(stream, base, v1, tmp_path, "standard", True)
    types = [e["type"] for e in control.events(limit=1000)]
    assert "retrain_triggered" in types and "validation_result" in types
    assert len(control.windows()) == 12
    if "promoted" in types:
        assert registry.resolve("champion") != "1" or "rolled_back" in types
