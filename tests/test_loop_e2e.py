"""End-to-end loop in one process: API + monitor + retrain worker with fake registry.

Synthetic data with a concept change the model can learn: women's income labels flip
to >50K after onset, and age shifts so the detectors can see something.
"""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from driftops.config import all_features, params
from driftops.drift.detectors import KSDetector, PSIDetector, WassersteinDetector
from driftops.model.registry import CHAMPION
from driftops.model.train import fit
from driftops.services.bootstrap import ensure_initial_reference
from driftops.services.inference.app import create_app
from driftops.services.monitor.worker import MonitorWorker
from driftops.services.references import ACTIVE, ReferenceCache
from driftops.services.reset import reset
from driftops.services.retrain.policy import PolicyState
from driftops.services.retrain.worker import STATE, RetrainWorker
from driftops.services.traffic import send_window
from driftops.simulator.runner import generate
from driftops.simulator.scenarios import validate
from driftops.store.control import ControlStore
from driftops.store.predictions import PredictionStore
from tests.conftest import synthetic_adult
from tests.fakes import MemoryRegistry, TestClientApi

NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
SIZE = 500


@pytest.fixture
def small_policy(monkeypatch):
    monkeypatch.setitem(params()["policy"], "min_labeled_rows", 1500)
    monkeypatch.setitem(params()["retrain"], "post_check_rows", 500)
    monkeypatch.setitem(params()["retrain"]["recipes"]["standard"], "reference_rows", 1000)


@pytest.fixture
def system(tmp_path, small_policy):
    base = synthetic_adult(4000, 0)
    v1 = fit("logistic_regression", base[all_features()], base["income"].to_numpy(), 0)
    registry = MemoryRegistry(v1)
    predictions = PredictionStore(tmp_path / "pred.db")
    control = ControlStore(tmp_path / "control.db")
    app = create_app(lambda: registry, tmp_path / "pred.db")
    client = TestClient(app)
    client.__enter__()
    api = TestClientApi(client)
    ensure_initial_reference(control, registry, tmp_path / "refs", frame=base)
    dets = [
        PSIDetector(),
        KSDetector(alpha=0.01),
        WassersteinDetector(thresholds=dict.fromkeys(NUMERIC, 0.1)),
    ]
    monitor = MonitorWorker(
        predictions, control, ReferenceCache(control, tmp_path / "refs"), dets, window_size=SIZE
    )
    retrain = RetrainWorker(
        predictions,
        control,
        registry,
        api,
        base,
        tmp_path / "refs",
        algorithm="logistic_regression",
    )
    yield {
        "registry": registry,
        "predictions": predictions,
        "control": control,
        "api": api,
        "monitor": monitor,
        "retrain": retrain,
        "base": base,
        "client": client,
    }
    client.__exit__(None, None, None)


CONCEPT = {
    "kind": "sudden_concept",
    "onset": 3,
    "windows": 14,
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


def run_stream(system, scenario, seed=1):
    pool = synthetic_adult(5000, 9)
    for window, truth in generate(validate(scenario), system["base"], pool, seed, SIZE):
        send_window(system["api"], system["control"], window, truth.as_dict())
        system["monitor"].tick()
        system["retrain"].tick()


def test_full_loop_detects_retrains_promotes_and_verifies(system):
    run_stream(system, CONCEPT)
    control, registry = system["control"], system["registry"]
    types = [e["type"] for e in control.events(limit=1000)]
    windows = control.windows()
    assert [w["id"] for w in windows] == list(range(1, 15))
    assert windows[0]["truth"]["drift_active"] is False and windows[5]["truth"]["drift_active"]
    assert all(w["severity"] == "none" for w in windows[:3])
    assert windows[3]["severity"] in ("medium", "high")
    order = [
        "reference_set",
        "window_analysed",
        "retrain_triggered",
        "collecting_labels",
        "training_started",
        "challenger_trained",
        "validation_result",
    ]
    positions = [types.index(t) for t in order]
    assert positions == sorted(positions), types
    attempt = control.get("retrain.attempts")[0]
    assert attempt["challenger_f1"] > attempt["champion_f1"]  # the concept change is learnable
    details = attempt["details"]
    for model in ("champion", "challenger"):
        assert sum(details["confusion"][model].values()) == attempt["rows"]
    assert details["mix"]["recent_rows"] + details["mix"]["validation_rows"] >= 1500
    assert details["mix"]["recent_weight_share"] > 0.5
    assert len(details["segments"]) == 3
    seg = details["segments"][0]["segments"]
    assert abs(sum(r["recent_share"] for r in seg) - 1) < 1e-6
    assert attempt["new_reference_id"] and attempt["old_reference_id"]
    assert "promoted" in types and "reference_swapped" in types
    assert registry.resolve(CHAMPION) == "2" and registry.resolve("previous") == "1"
    served = system["client"].get("/model-info").json()["model_version"]
    assert served == registry.resolve(CHAMPION)
    assert control.get(ACTIVE) != control.get("reference.initial")
    assert "verify_passed" in types or "rolled_back" in types
    # explainer payload for a categorical and a numeric feature are stored per window
    assert control.feature_payload(5, "sex")["ks"] is None
    assert control.feature_payload(5, "age")["ks"]["d"] > 0
    assert windows[-1]["f1"] is not None and windows[-1]["labeled"] == SIZE


def test_no_drift_never_retrains(system):
    run_stream(system, {"kind": "none", "windows": 8, "onset": 8})
    types = {e["type"] for e in system["control"].events(limit=1000)}
    assert "retrain_triggered" not in types and "training_started" not in types
    assert system["registry"].resolve(CHAMPION) == "1"


def test_failed_live_check_rolls_back(system):
    class Never:
        """A promoted model that never predicts >50K."""

        named_steps = {"clf": object()}

        def predict_proba(self, x):
            import numpy as np

            return np.column_stack([np.ones(len(x)), np.zeros(len(x))])

    reg, control, retrain = system["registry"], system["control"], system["retrain"]
    reg.models["2"] = Never()
    reg.set_alias("previous", "1")
    reg.set_alias(CHAMPION, "2")
    system["api"].reload()
    initial_ref = control.get(ACTIVE)
    control.set("reference.previous", initial_ref)
    control.set(ACTIVE, 999)
    state = PolicyState(
        stage="verifying",
        verify_from_log_id=0,
        promoted_version="2",
        old_version="1",
        last_window=1,
    )
    control.set(STATE, state.as_dict())
    pool = synthetic_adult(600, 3)
    send_window(system["api"], control, pool)
    retrain.tick()
    types = [e["type"] for e in control.events(limit=100)]
    assert "rolled_back" in types
    assert reg.resolve(CHAMPION) == "1"
    assert system["client"].get("/model-info").json()["model_version"] == "1"
    assert control.get(ACTIVE) == initial_ref
    assert retrain.state().stage == "watching" and retrain.state().cooldown_until > 10


def test_manual_requests(system):
    control = system["control"]
    run_stream(system, {"kind": "none", "windows": 4, "onset": 4})
    control.set("request.retrain", True)
    system["retrain"].tick()
    types = [e["type"] for e in control.events(limit=500)]
    assert "training_started" in types and "validation_result" in types
    control.set("request.rollback", True)
    system["retrain"].tick()
    types = [e["type"] for e in control.events(limit=500)]
    assert "rolled_back" in types or "rollback_failed" in types


def test_reset_restores_clean_state(system):
    run_stream(system, CONCEPT)
    control, reg = system["control"], system["registry"]
    out = reset(control, system["predictions"], reg, system["api"], workers=())
    assert out["model_version"] == "1"
    assert reg.resolve(CHAMPION) == "1" and reg.resolve("previous") is None
    assert system["predictions"].max_id() == 0
    assert control.windows() == [] and control.get(STATE) is None
    assert control.get(ACTIVE) == control.get("reference.initial")
    events_after = control.events()
    assert [e["type"] for e in events_after] == ["reset"]
    assert events_after[0]["id"] > 1  # ids keep increasing so open pages see the reset
    assert control.get("system.paused") is False
    # numbering restarts, so old windows cannot pollute the policy
    run_stream(system, {"kind": "none", "windows": 2, "onset": 2})
    assert [w["id"] for w in control.windows()] == [1, 2]
    assert system["predictions"].frame(1, 1)["model_version"].iloc[0] == "1"


def test_paused_workers_do_nothing(system):
    control = system["control"]
    control.set("system.paused", True)
    pool = synthetic_adult(SIZE, 4)
    send_window(system["api"], control, pool)
    assert system["monitor"].tick() == 0
    system["retrain"].tick()
    assert control.get("heartbeat.monitor")["status"] == "paused"
    assert control.get("heartbeat.retrain")["status"] == "paused"
    assert isinstance(pd.Timestamp.now(), pd.Timestamp)
