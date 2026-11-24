"""Inference API.

Endpoints: POST /predict, POST /predict/batch, POST /labels, GET /health (readiness),
GET /live, GET /model-info, POST /reload (hot swap to the current champion), GET /metrics.

Run locally:  uvicorn driftops.services.inference.app:app --port 8001
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from driftops.config import STATE_DIR, all_features, params
from driftops.services.inference.model_holder import ModelHolder
from driftops.store.predictions import LoggedPrediction, PredictionStore

log = logging.getLogger(__name__)
MAX_BATCH = 5000


class Record(BaseModel):
    """One person from the Adult census schema. Missing values are allowed."""

    model_config = ConfigDict(extra="ignore")

    age: float | None = None
    education_num: float | None = None
    capital_gain: float | None = None
    capital_loss: float | None = None
    hours_per_week: float | None = None
    workclass: str | None = None
    education: str | None = None
    marital_status: str | None = None
    occupation: str | None = None
    relationship: str | None = None
    race: str | None = None
    sex: str | None = None
    native_country: str | None = None


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction: int
    probability: float
    model_version: str
    log_id: int
    latency_ms: float


class BatchRequest(BaseModel):
    records: list[Record] = Field(min_length=1, max_length=MAX_BATCH)
    source: str = "api"


class BatchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    first_log_id: int
    count: int
    model_version: str
    predictions: list[int]
    probabilities: list[float]
    latency_ms_per_row: float


class LabelItem(BaseModel):
    log_id: int
    label: int = Field(ge=0, le=1)


class LabelsRequest(BaseModel):
    """Either a list of {log_id, label}, or first_log_id plus labels in order."""

    items: list[LabelItem] | None = None
    first_log_id: int | None = None
    labels: list[int] | None = None

    def pairs(self) -> list[tuple[int, int]]:
        if self.items:
            return [(i.log_id, i.label) for i in self.items]
        if self.first_log_id is not None and self.labels:
            if any(v not in (0, 1) for v in self.labels):
                raise ValueError("Labels must be 0 or 1.")
            return [(self.first_log_id + i, v) for i, v in enumerate(self.labels)]
        raise ValueError("Send either 'items' or 'first_log_id' with 'labels'.")


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.predictions = Counter(
            "predictions_total", "Rows scored", ["model_version"], registry=self.registry
        )
        self.latency = Histogram(
            "prediction_latency_seconds",
            "Time to score one request",
            ["endpoint"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
            registry=self.registry,
        )
        self.errors = Counter(
            "prediction_errors_total", "Failed requests", ["endpoint"], registry=self.registry
        )
        self.labels = Counter("labels_total", "Labels received", registry=self.registry)
        self.model_version = Gauge(
            "serving_model_version", "Version number being served", registry=self.registry
        )
        self.reloads = Counter("model_reloads_total", "Reloads", registry=self.registry)


def _to_frame(records: list[Record]) -> pd.DataFrame:
    df = pd.DataFrame([r.model_dump() for r in records], columns=all_features())
    numeric = params()["data"]["numeric"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in df.columns.difference(numeric):
        df[col] = df[col].astype(object).where(df[col].notna(), float("nan"))
    return df


def create_app(
    registry_factory: Callable[[], Any],
    store_path: Path | str,
    retry_seconds: float = 10.0,
) -> FastAPI:
    holder = ModelHolder(registry_factory)
    store = PredictionStore(store_path)
    metrics = Metrics()

    async def retry_until_loaded() -> None:
        while holder.current is None:
            await asyncio.sleep(retry_seconds)
            if holder.try_load():
                metrics.model_version.set(float(holder.current.version))

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        task = None
        if holder.try_load():
            metrics.model_version.set(float(holder.current.version))
        else:
            task = asyncio.create_task(retry_until_loaded())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Inference API", version="1.0", lifespan=lifespan)
    app.state.holder = holder
    app.state.store = store
    app.state.metrics = metrics

    @app.exception_handler(RequestValidationError)
    async def friendly_validation(_: Request, exc: RequestValidationError):
        problems = [
            f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": "The request body does not match the expected record format.",
                "problems": problems[:10],
                "fix": "Send JSON with the 13 Adult features; see GET /model-info for names.",
            },
        )

    def require_model():
        current = holder.current
        if current is None:
            raise HTTPException(
                503,
                detail={
                    "error": "No model is loaded yet.",
                    "reason": holder.last_error,
                    "fix": "Wait for the registry to come up, or call POST /reload.",
                },
            )
        return current

    def score(records: list[Record], endpoint: str, source: str):
        current = require_model()
        start = time.perf_counter()
        try:
            frame = _to_frame(records)
            proba = current.model.predict_proba(frame)[:, 1]
        except Exception as exc:
            metrics.errors.labels(endpoint).inc()
            raise HTTPException(500, detail={"error": f"The model failed to score: {exc}"}) from exc
        elapsed = time.perf_counter() - start
        metrics.latency.labels(endpoint).observe(elapsed)
        per_row_ms = elapsed * 1000 / len(records)
        preds = (proba >= 0.5).astype(int)
        rows = [
            LoggedPrediction(
                r.model_dump(), int(p), float(q), current.version, per_row_ms, source=source
            )
            for r, p, q in zip(records, preds, proba, strict=True)
        ]
        first_id = store.insert_many(rows)
        metrics.predictions.labels(current.version).inc(len(records))
        return current, preds, proba, first_id, per_row_ms

    @app.post("/predict", response_model=PredictResponse)
    def predict(record: Record, source: str = "api") -> PredictResponse:
        current, preds, proba, first_id, ms = score([record], "predict", source)
        return PredictResponse(
            prediction=int(preds[0]),
            probability=round(float(proba[0]), 6),
            model_version=current.version,
            log_id=first_id,
            latency_ms=round(ms, 3),
        )

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest) -> BatchResponse:
        current, preds, proba, first_id, ms = score(body.records, "batch", body.source)
        return BatchResponse(
            first_log_id=first_id,
            count=len(body.records),
            model_version=current.version,
            predictions=[int(p) for p in preds],
            probabilities=[round(float(q), 6) for q in proba],
            latency_ms_per_row=round(ms, 4),
        )

    @app.post("/labels")
    def labels(body: LabelsRequest) -> dict[str, int]:
        try:
            pairs = body.pairs()
        except ValueError as exc:
            raise HTTPException(422, detail={"error": str(exc)}) from exc
        updated = store.set_labels(pairs)
        metrics.labels.inc(updated)
        return {"received": len(pairs), "updated": updated}

    @app.get("/live")
    def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health")
    def health(response: Response) -> dict[str, Any]:
        current = holder.current
        if current is None:
            response.status_code = 503
            return {"status": "not ready", "reason": holder.last_error}
        return {"status": "ready", "model_version": current.version}

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        current = require_model()
        return {
            "model_version": current.version,
            "algorithm": current.algorithm,
            "loaded_at": current.loaded_at,
            "features": {
                "numeric": params()["data"]["numeric"],
                "categorical": params()["data"]["categorical"],
            },
            "logged_rows": store.max_id(),
        }

    @app.post("/reload")
    def reload() -> dict[str, Any]:
        before = holder.current.version if holder.current else None
        try:
            loaded = holder.load_champion()
        except Exception as exc:
            raise HTTPException(
                503,
                detail={
                    "error": f"Reload failed; still serving version {before}.",
                    "reason": str(exc),
                },
            ) from exc
        metrics.reloads.inc()
        metrics.model_version.set(float(loaded.version))
        return {"previous_version": before, "model_version": loaded.version}

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def _default_app() -> FastAPI:
    from driftops.model.registry import MlflowRegistry

    name = os.environ.get("MODEL_NAME", params()["model"]["registered_name"])
    db = os.environ.get("PREDICTIONS_DB", str(STATE_DIR / "predictions.db"))
    return create_app(lambda: MlflowRegistry(name), db)


def __getattr__(name: str) -> Any:
    # Build the real app lazily so importing this module in tests never touches MLflow.
    if name == "app":
        return _default_app()
    raise AttributeError(name)
