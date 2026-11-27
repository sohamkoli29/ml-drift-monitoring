from __future__ import annotations

from driftops.services.retrain.policy import (
    PolicyState,
    after_attempt,
    after_verification,
    labels_ready,
    observe_window,
    qualifies,
)


def win(i, severity="medium", agreeing=2, applicable=3, start=None):
    return {
        "id": i,
        "severity": severity,
        "n_agreeing": agreeing,
        "n_applicable": applicable,
        "start_id": start or (i - 1) * 1000 + 1,
    }


def feed(state, windows):
    events = []
    for w in windows:
        state, ev = observe_window(state, w)
        events += [e["type"] for e in ev]
    return state, events


def test_high_once_triggers_immediately_and_marks_onset():
    state, events = feed(PolicyState(), [win(1, "none", 0, 0), win(2, "high", 3, 3)])
    assert state.stage == "collecting" and events == ["retrain_triggered"]
    assert state.onset_window == 2 and state.onset_log_id == 1001


def test_three_medium_in_a_row_trigger_with_onset_at_first():
    state, events = feed(PolicyState(), [win(1), win(2), win(3)])
    assert events == ["drift_detected", "drift_detected", "retrain_triggered"]
    assert state.onset_window == 1


def test_streak_resets_on_quiet_window():
    state, _ = feed(PolicyState(), [win(1), win(2), win(3, "none", 0, 0), win(4), win(5)])
    assert state.stage == "watching" and state.streak == 2


def test_agreement_required():
    ok, why = qualifies(win(1, "high", 1, 3))
    assert not ok and "2 needed" in why
    state, events = feed(PolicyState(), [win(1, "high", 1, 3)])
    assert state.stage == "watching" and events == []


def test_categorical_only_drift_needs_only_psi():
    # only PSI can see categorical features, so one agreeing detector is enough
    assert qualifies(win(1, "high", 1, 1))[0]
    state, _ = feed(PolicyState(), [win(1, "high", 1, 1)])
    assert state.stage == "collecting"


def test_cooldown_after_attempt_and_after_rollback():
    state, _ = feed(PolicyState(), [win(1, "high", 3, 3)])
    after_attempt(state, promoted=False, verify_from_log_id=None)
    assert state.stage == "watching" and state.cooldown_until == 5
    state, events = feed(state, [win(2, "high", 3, 3), win(3, "high", 3, 3), win(4, "high", 3, 3)])
    assert events == ["cooldown"] * 3 and state.stage == "watching"
    state, events = feed(state, [win(5, "high", 3, 3)])
    assert events == ["retrain_triggered"]
    after_attempt(state, promoted=True, verify_from_log_id=5000)
    assert state.stage == "verifying" and state.verify_from_log_id == 5000
    after_verification(state, rolled_back=True)
    assert state.stage == "watching" and state.cooldown_until == 16


def test_labels_ready_threshold():
    state = PolicyState(stage="collecting")
    assert not labels_ready(state, 3999) and labels_ready(state, 4000)
    assert not labels_ready(PolicyState(), 10_000)


def test_state_roundtrip_ignores_unknown_keys():
    s = PolicyState(stage="collecting", streak=2)
    back = PolicyState.from_dict({**s.as_dict(), "future_field": 1})
    assert back == s


def test_latency_gate_ignores_timing_noise_but_catches_real_slowdowns(monkeypatch):
    import numpy as np
    import pandas as pd

    from driftops.services.retrain import challenger as ch

    class Model:
        def __init__(self, p):
            self.p = p

        def predict_proba(self, x):
            return np.column_stack([1 - self.p * np.ones(len(x)), self.p * np.ones(len(x))])

    val = pd.DataFrame(
        {f: [0.0] * 10 for f in __import__("driftops.config", fromlist=["x"]).all_features()}
    )
    val["label"] = [1] * 5 + [0] * 5
    times = iter([0.010, 0.017, 0.010, 0.100])  # champion, challenger per call
    monkeypatch.setattr(ch, "ms_per_row", lambda m, x: next(times))
    noisy = ch.validate(Model(0.4), Model(0.6), val)  # 1.7x slower but only 0.007 ms/row
    assert noisy.promote, noisy.reason
    slow = ch.validate(Model(0.4), Model(0.6), val)  # 10x and 0.09 ms/row slower
    assert not slow.promote and "slower" in slow.reason
