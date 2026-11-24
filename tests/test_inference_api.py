from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from driftops.services.inference.app import create_app
from driftops.store.predictions import LoggedPrediction, PredictionStore
from tests.fakes import FakeModel, FakeRegistry

RECORD = {
    "age": 50,
    "education_num": 13,
    "capital_gain": 0,
    "capital_loss": 0,
    "hours_per_week": 40,
    "workclass": "Private",
    "education": "Bachelors",
    "marital_status": "Married-civ-spouse",
    "occupation": None,
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "native_country": "United-States",
}


@pytest.fixture
def registry():
    return FakeRegistry({"1": FakeModel(), "2": FakeModel(shift=0.3)})


@pytest.fixture
def client(tmp_path, registry):
    app = create_app(lambda: registry, tmp_path / "p.db", retry_seconds=0.05)
    with TestClient(app) as c:
        yield c


def test_predict_logs_row_with_version_and_nan_safe_json(client):
    r = client.post("/predict", json=RECORD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] == "1" and body["log_id"] == 1
    assert body["probability"] == pytest.approx(0.5)
    df = client.app.state.store.frame()
    assert len(df) == 1 and df.loc[0, "model_version"] == "1"
    assert df.loc[0, "occupation"] is None  # missing stays null in the JSON log
    assert df["label"].isna().all()  # labels arrive later


def test_batch_returns_first_log_id_and_labels_attach(client):
    client.post("/predict", json=RECORD)
    recs = [dict(RECORD, age=a) for a in (20, 30, 80)]
    r = client.post("/predict/batch", json={"records": recs, "source": "sim"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["first_log_id"] == 2 and body["count"] == 3
    assert body["predictions"] == [0, 0, 1]
    lab = client.post("/labels", json={"first_log_id": 2, "labels": [0, 1, 1]})
    assert lab.json() == {"received": 3, "updated": 3}
    lab2 = client.post("/labels", json={"items": [{"log_id": 1, "label": 1}]})
    assert lab2.json()["updated"] == 1
    store = client.app.state.store
    assert store.count(labeled_only=True) == 4
    assert set(store.frame()["source"]) == {"api", "sim"}


def test_labels_reject_bad_input(client):
    assert client.post("/labels", json={}).status_code == 422
    r = client.post("/labels", json={"first_log_id": 1, "labels": [2]})
    assert r.status_code == 422


def test_validation_error_is_plain_language(client):
    r = client.post("/predict", json={"age": "old"})
    assert r.status_code == 422
    body = r.json()
    assert "expected record format" in body["error"] and body["problems"]
    assert client.post("/predict/batch", json={"records": []}).status_code == 422


def test_reload_hot_swaps_to_new_champion(client, registry):
    assert client.get("/model-info").json()["model_version"] == "1"
    registry.set_alias("champion", "2")
    r = client.post("/reload")
    assert r.json() == {"previous_version": "1", "model_version": "2"}
    assert client.post("/predict", json=RECORD).json()["model_version"] == "2"
    assert registry.loaded == ["1", "2"]  # loaded by resolved version, never by alias


def test_failed_reload_keeps_serving_old_model(client, registry):
    registry.set_alias("champion", "9")
    r = client.post("/reload")
    assert r.status_code == 503 and "still serving version 1" in r.json()["detail"]["error"]
    assert client.get("/health").json()["model_version"] == "1"


def test_health_not_ready_then_recovers(tmp_path):
    reg = FakeRegistry(aliases={})
    app = create_app(lambda: reg, tmp_path / "p.db", retry_seconds=0.05)
    with TestClient(app) as c:
        assert c.get("/live").status_code == 200
        r = c.get("/health")
        assert r.status_code == 503 and "no 'champion'" in r.json()["reason"]
        assert c.post("/predict", json=RECORD).status_code == 503
        reg.set_alias("champion", "1")
        import time

        for _ in range(50):
            if c.get("/health").status_code == 200:
                break
            time.sleep(0.05)
        assert c.get("/health").json() == {"status": "ready", "model_version": "1"}


def test_model_failure_counts_error(tmp_path):
    reg = FakeRegistry({"1": FakeModel(fail=True)})
    app = create_app(lambda: reg, tmp_path / "p.db")
    with TestClient(app) as c:
        assert c.post("/predict", json=RECORD).status_code == 500
        text = c.get("/metrics").text
        assert 'prediction_errors_total{endpoint="predict"} 1.0' in text


def test_metrics_exposed(client):
    client.post("/predict/batch", json={"records": [RECORD] * 5})
    text = client.get("/metrics").text
    assert 'predictions_total{model_version="1"} 5.0' in text
    assert "serving_model_version 1.0" in text
    assert "prediction_latency_seconds_bucket" in text


def test_store_frame_ranges_and_stats(tmp_path):
    store = PredictionStore(tmp_path / "s.db")
    rows = [LoggedPrediction({"age": float(i)}, i % 2, 0.5, "1", 2.0) for i in range(10)]
    first = store.insert_many(rows)
    assert first == 1 and store.max_id() == 10
    part = store.frame(3, 5)
    assert part["id"].tolist() == [3, 4, 5] and part["age"].tolist() == [2.0, 3.0, 4.0]
    assert store.recent_stats()["p50_ms"] == 2.0
    store.clear()
    assert store.max_id() == 0
    assert store.insert_many(rows[:1]) == 1  # numbering restarts after a reset
    with pytest.raises(ValueError):
        store.insert_many([])
