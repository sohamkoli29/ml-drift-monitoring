"""Gateway against an in-process inference API, workers and an in-memory registry."""

from __future__ import annotations

import io
import json
import time

import joblib
import pytest
from fastapi.testclient import TestClient

from driftops.config import all_features, params
from driftops.drift.detectors import KSDetector, PSIDetector, WassersteinDetector
from driftops.model.train import fit
from driftops.services.bootstrap import ensure_initial_reference
from driftops.services.gateway.app import create_app as create_gateway
from driftops.services.inference.app import create_app as create_inference
from driftops.services.monitor.worker import MonitorWorker
from driftops.services.references import ReferenceCache
from driftops.services.retrain.worker import RetrainWorker
from driftops.store.control import ControlStore
from driftops.store.predictions import PredictionStore
from tests.conftest import synthetic_adult
from tests.fakes import MemoryRegistry, TestClientApi

NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setitem(params()["monitor"], "window_size", 500)
    base = synthetic_adult(3000, 0)
    frames = {
        "reference": base,
        "production": synthetic_adult(3000, 1),
        "holdout": synthetic_adult(1000, 2),
    }
    v1 = fit("logistic_regression", base[all_features()], base["income"].to_numpy(), 0)
    registry = MemoryRegistry(v1)
    predictions = PredictionStore(tmp_path / "pred.db")
    control = ControlStore(tmp_path / "control.db")
    inference = TestClient(create_inference(lambda: registry, tmp_path / "pred.db"))
    inference.__enter__()
    api = TestClientApi(inference)
    ensure_initial_reference(control, registry, tmp_path / "refs", frame=base)
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "a.js").write_text("console.log(1)")
    gateway = create_gateway(
        control,
        predictions,
        lambda: registry,
        lambda: api,
        tmp_path / "refs",
        static_dir=dist,
        stream_poll=0.05,
        frames_loader=lambda: frames,
        stream_max_seconds=1.0,
    )
    client = TestClient(gateway)
    dets = [
        PSIDetector(),
        KSDetector(alpha=0.01),
        WassersteinDetector(thresholds=dict.fromkeys(NUMERIC, 0.1)),
    ]
    monitor = MonitorWorker(
        predictions, control, ReferenceCache(control, tmp_path / "refs"), dets, window_size=500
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
        "client": client,
        "control": control,
        "registry": registry,
        "monitor": monitor,
        "retrain": retrain,
        "predictions": predictions,
        "gateway": gateway,
    }
    gateway.state.jobs.stop()
    inference.__exit__(None, None, None)


def wait_job(client, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get("/api/traffic/job").json()
        if not job["busy"]:
            return job["job"]
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_status_and_spa(env):
    c = env["client"]
    st = c.get("/api/status").json()
    assert st["serving"]["model_version"] == "1" and st["stage"] == "watching"
    assert st["rows"] == 0 and len(st["limitations"]) >= 5
    assert c.get("/").text == "<html>app</html>"
    assert c.get("/decisions/anything").text == "<html>app</html>"  # SPA fallback
    assert c.get("/assets/a.js").text == "console.log(1)"
    assert c.get("/api/nope").status_code == 404


def test_scenario_job_windows_explainers_and_heatgrid(env):
    c, monitor = env["client"], env["monitor"]
    r = c.post(
        "/api/traffic/scenario",
        json={"scenario": "sudden_strong", "seed": 1, "interval": 0, "windows": 4},
    )
    assert r.status_code == 200, r.text
    assert c.post("/api/traffic/scenario", json={"scenario": "none"}).status_code in (200, 409)
    job = wait_job(c)
    assert job["status"] == "done" and job["sent_rows"] >= 2000
    monitor.tick()
    windows = c.get("/api/windows").json()
    assert len(windows) >= 4
    w = windows[0]
    assert w["truth"] is not None and "levels" in w
    detail = c.get(f"/api/windows/{w['id']}/features/age").json()
    assert detail["ks"]["d"] >= 0 and "psi" in detail["scores"]
    cat = c.get(f"/api/windows/{w['id']}/features/occupation").json()
    assert cat["ks"] is None and cat["psi"]["labels"][-1] == "__OTHER__"
    assert c.get("/api/windows/1/features/nope").status_code == 404
    assert c.get("/api/windows/999").json()["error"].startswith("Window 999")
    grid = c.get("/api/heatgrid").json()
    assert grid["windows"] and "age" in grid["windows"][0]["cells"]
    perf = c.get("/api/performance").json()
    assert perf["windows"][0]["f1"] is not None
    traffic = c.get("/api/traffic").json()
    assert traffic["by_source"]["sim"] >= 2000 and traffic["p50_ms"] is not None


def test_unknown_scenario_is_friendly(env):
    r = env["client"].post("/api/traffic/scenario", json={"scenario": "zzz"})
    assert r.status_code == 404 and "Available" in r.json()["error"]


def test_sse_stream_replays_events_after_id(env):
    control = env["control"]
    first = control.emit("demo_note", "hello")
    control.emit("demo_note", "world")
    with env["client"].stream("GET", f"/api/stream?after={first - 1}") as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        lines = list(resp.iter_lines())
    data = [json.loads(x[5:]) for x in lines if x.startswith("data:")]
    assert [d["caption"] for d in data] == ["hello", "world"]
    assert any(x.startswith("event: demo_note") for x in lines)


def test_actions_and_reset(env):
    c, control, reg = env["client"], env["control"], env["registry"]
    assert c.post("/api/actions/rollback").status_code == 409  # nothing to roll back to
    c.post("/api/actions/retrain")
    assert control.get("request.retrain") is True
    assert c.post("/api/actions/auto", json={"enabled": False}).json() == {"auto_retrain": False}
    assert c.get("/api/status").json()["auto_retrain"] is False
    assert c.post("/api/actions/recipe", json={"name": "strong"}).status_code == 200
    assert c.post("/api/actions/recipe", json={"name": "zzz"}).status_code == 422
    c.post("/api/traffic/scenario", json={"scenario": "none", "interval": 0, "windows": 2})
    wait_job(c)
    assert c.post("/api/reset", json={}).status_code == 400
    reg.set_alias("champion", "1")
    out = c.post("/api/reset", json={"confirm": True}).json()
    assert out["model_version"] == "1"
    st = c.get("/api/status").json()
    assert st["rows"] == 0 and st["paused"] is False and st["auto_retrain"] is True


def test_try_one_record(env):
    rec = synthetic_adult(1, 5)[all_features()].iloc[0].to_dict()
    rec = {k: (None if v != v else v) for k, v in rec.items()}
    r = env["client"].post("/api/predict", json=rec)
    assert r.status_code == 200 and r.json()["model_version"] == "1"


def test_csv_upload_with_labels_and_drift_sliders(env):
    c = env["client"]
    df = synthetic_adult(1200, 7)
    df["income"] = df["income"].map({1: ">50K", 0: "<=50K"})
    buf = io.BytesIO(df.to_csv(index=False).encode())
    effects = json.dumps([{"type": "shift_std", "feature": "age", "amount": 1.0}])
    r = c.post(
        "/api/traffic/upload",
        files={"file": ("x.csv", buf, "text/csv")},
        data={"effects": effects, "interval": "0"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["labels"] is True and body["rows"] == 1200 and "200 rows" in body["note"]
    wait_job(c)
    assert env["predictions"].count(labeled_only=True) == 1200
    bad = io.BytesIO(b"age,sex\n30,Male\n")
    r = c.post("/api/traffic/upload", files={"file": ("bad.csv", bad, "text/csv")})
    assert r.status_code == 422 and "workclass" in r.json()["missing"]


def test_model_upload_validates_registers_and_serves(env, tmp_path):
    c, reg = env["client"], env["registry"]
    base = synthetic_adult(800, 3)
    pipe = fit("logistic_regression", base[all_features()], base["income"].to_numpy(), 1)
    path = tmp_path / "m.joblib"
    joblib.dump(pipe, path)
    with path.open("rb") as fh:
        r = c.post("/api/models/upload", files={"file": ("m.joblib", fh)}, data={"serve": "true"})
    assert r.status_code == 200, r.text
    assert r.json()["version"] == "2" and reg.resolve("champion") == "2"
    assert c.get("/api/status").json()["serving"]["model_version"] == "2"
    joblib.dump({"not": "a model"}, path)
    with path.open("rb") as fh:
        r = c.post("/api/models/upload", files={"file": ("bad.joblib", fh)})
    assert r.status_code == 422 and "predict_proba" in r.json()["problems"][0]
    r = c.post("/api/models/upload", files={"file": ("junk.joblib", io.BytesIO(b"junk"))})
    assert r.status_code == 422 and "joblib" in r.json()["error"]
    models = c.get("/api/models").json()
    assert [v["version"] for v in models["versions"]] == [] or models["history"]


def test_demo_starts_with_reset_and_narrates(env):
    c, control = env["client"], env["control"]
    r = c.post("/api/demo/start", json={"interval": 0.5})
    assert r.status_code == 200 and r.json()["onset_window"] == 7
    time.sleep(0.3)
    notes = [e for e in control.events(limit=50) if e["type"] == "demo_note"]
    assert notes and notes[0]["caption"].startswith("Normal traffic")
    assert c.post("/api/demo/stop").json()["status"] == "stopped"
    assert control.get("demo") == {"active": False}


def test_results_placeholder(env):
    body = env["client"].get("/api/results").json()
    assert "available" in body


def test_retraining_page_data_with_swap_effect(env, monkeypatch):
    monkeypatch.setitem(params()["policy"], "min_labeled_rows", 1500)
    monkeypatch.setitem(params()["retrain"], "post_check_rows", 500)
    monkeypatch.setitem(params()["retrain"]["recipes"]["standard"], "reference_rows", 1000)
    c, control = env["client"], env["control"]
    assert c.get("/api/retraining").json() == {"attempts": []}
    assert c.get("/api/retraining/0").status_code == 404
    from driftops.services.traffic import send_window
    from driftops.simulator.runner import generate
    from driftops.simulator.scenarios import validate
    from tests.fakes import TestClientApi

    sc = validate(
        {
            "kind": "sudden_concept",
            "onset": 2,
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
    api = env["retrain"].api
    assert isinstance(api, TestClientApi)
    for w, t in generate(sc, synthetic_adult(3000, 0), synthetic_adult(5000, 9), 1, 500):
        send_window(api, control, w, t.as_dict())
        env["monitor"].tick()
        env["retrain"].tick()
    listing = c.get("/api/retraining").json()["attempts"]
    assert listing and listing[0]["has_details"]
    body = c.get("/api/retraining/0").json()
    assert body["attempt"]["details"]["confusion"]["challenger"]
    assert body["windows"] and "reference_id" in body["windows"][0]
    if body["attempt"]["promote"]:
        swap = body["swap"]
        assert swap["window_id"] > body["attempt"]["promoted_after_window"]
        top = swap["features"][0]
        assert top["psi_old_reference"] >= top["psi_new_reference"]
