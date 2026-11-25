from __future__ import annotations

import numpy as np
import pytest

from driftops.drift.detectors import KSDetector, PSIDetector, WassersteinDetector
from driftops.simulator.effects import apply_effects, apply_label_effects, reference_stats
from driftops.simulator.offline import run
from driftops.simulator.runner import generate, raw_windows
from driftops.simulator.scenarios import ScenarioError, available, load, validate
from tests.conftest import synthetic_adult

NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]


def test_all_shipped_scenarios_load():
    names = available()
    for kind in ("none", "sudden", "gradual", "sudden_concept"):
        assert any(n == kind or n.startswith(kind + "_") for n in names)
    for variant in ("strong", "weak"):
        assert f"sudden_{variant}" in names and f"gradual_{variant}" in names
    for name in names:
        sc = load(name)
        assert sc.windows >= 19


def test_intensity_profiles():
    sudden = validate({"kind": "sudden", "onset": 3, "windows": 10})
    assert [sudden.intensity(i) for i in range(5)] == [0, 0, 0, 1, 1]
    gradual = validate({"kind": "gradual", "onset": 2, "ramp": 4, "windows": 10})
    assert [gradual.intensity(i) for i in range(8)] == [0, 0, 0.25, 0.5, 0.75, 1, 1, 1]
    assert validate({"kind": "none"}).intensity(50) == 0


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"kind": "wobbly"}, "kind must be"),
        ({"kind": "sudden", "effects": [{"type": "shift_std", "feature": "zzz"}]}, "unknown"),
        ({"kind": "sudden", "effects": [{"type": "shift_std", "feature": "age"}]}, "amount"),
        (
            {"kind": "none", "effects": [{"type": "shift_std", "feature": "age", "amount": 1}]},
            "must not",
        ),
        ({"kind": "sudden_concept"}, "needs label_effects"),
        (
            {"kind": "sudden", "label_effects": [{"type": "set_label", "value": 3, "rate": 1}]},
            "value 0 or 1",
        ),
    ],
)
def test_validation_messages(raw, message):
    with pytest.raises(ScenarioError, match=message):
        validate(raw)


def test_unknown_scenario_lists_available():
    with pytest.raises(ScenarioError, match="Available"):
        load("does_not_exist")


def test_shift_scale_swap_effects():
    ref = synthetic_adult(5000, 0)
    stats = reference_stats(ref)
    rng = np.random.default_rng(0)
    effects = [
        {"type": "shift_std", "feature": "age", "amount": 0.5},
        {"type": "scale_std", "feature": "hours_per_week", "amount": 2.0},
        {"type": "swap_category", "feature": "sex", "from": "Male", "to": "Female", "share": 1.0},
    ]
    out = apply_effects(ref, effects, 1.0, stats, rng)
    shift = (out["age"].mean() - ref["age"].mean()) / stats["age"][1]
    assert shift == pytest.approx(0.5, abs=0.05)
    assert out["hours_per_week"].std() > 1.4 * ref["hours_per_week"].std()  # folded at 1 and 99
    assert (out["sex"] == "Male").sum() == 0
    assert out["age"].between(17, 90).all() and (out["age"] % 1 == 0).all()
    assert ref["sex"].eq("Male").any()  # input untouched
    half = apply_effects(ref, effects[:1], 0.5, stats, rng)
    assert (half["age"].mean() - ref["age"].mean()) / stats["age"][1] == pytest.approx(
        0.25, abs=0.05
    )


def test_label_effects_only_touch_matching_rows():
    df = synthetic_adult(2000, 1)
    df["income"] = 0
    eff = [
        {
            "type": "set_label",
            "value": 1,
            "rate": 1.0,
            "when": [{"feature": "sex", "op": "eq", "value": "Female"}],
        }
    ]
    out, changed = apply_label_effects(df, eff, 1.0, np.random.default_rng(0))
    assert changed == (df["sex"] == "Female").sum()
    assert out.loc[df["sex"] == "Male", "income"].eq(0).all()


def test_generate_records_ground_truth_and_reshuffles_past_pool():
    ref, pool = synthetic_adult(3000, 0), synthetic_adult(2500, 1)
    sc = validate(
        {
            "kind": "sudden",
            "onset": 2,
            "windows": 5,
            "effects": [{"type": "shift_std", "feature": "age", "amount": 1.0}],
        }
    )
    out = list(generate(sc, ref, pool, seed=7, size=1000))
    assert len(out) == 5  # pool holds 2 windows; the rest come from reshuffles
    truths = [t for _, t in out]
    assert [t.drift_active for t in truths] == [False, False, True, True, True]
    assert truths[3].shifted_features == ["age"] and truths[0].shifted_features == []
    again = list(generate(sc, ref, pool, seed=7, size=1000))
    assert out[4][0].equals(again[4][0])  # deterministic
    assert sum(1 for _ in raw_windows(pool, 0, 1000, 5)) == 5


def test_strength_scales_effects():
    ref, pool = synthetic_adult(3000, 0), synthetic_adult(2000, 1)
    raw = {
        "kind": "sudden",
        "onset": 0,
        "windows": 1,
        "effects": [{"type": "shift_std", "feature": "age", "amount": 1.0}],
    }
    strong = next(generate(validate(raw), ref, pool, 0))[0]
    weak = next(generate(validate({**raw, "strength": 0.25}), ref, pool, 0))[0]
    assert strong["age"].mean() - weak["age"].mean() > 5


def test_offline_run_detects_strong_drift_and_scores_explanations():
    ref, pool = synthetic_adult(6000, 0), synthetic_adult(4000, 1)
    sc = validate(
        {
            "kind": "sudden",
            "onset": 2,
            "windows": 4,
            "effects": [{"type": "shift_std", "feature": "age", "amount": 1.0}],
        }
    )
    dets = [
        PSIDetector(),
        KSDetector(alpha=0.01),
        WassersteinDetector(thresholds=dict.fromkeys(NUMERIC, 0.1)),
    ]
    rows = run(sc, 0, ref, pool, model=None, detectors=dets)
    assert [r["drift_active"] for r in rows] == [False, False, True, True]
    assert rows[3]["severity"] == "high" and rows[3]["top_features"][0] == "age"
    assert rows[3]["recall_at_k"] == 1.0
    assert rows[0]["precision_at_k"] is None
