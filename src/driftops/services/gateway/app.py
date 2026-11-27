"""Gateway: the single URL. Serves the built React app and every /api/* endpoint, and
streams live updates over Server-Sent Events (/api/stream). It reads the control and
prediction databases directly and talks to the inference API and MLflow server-side, so
the browser never needs MLflow, Grafana, Prometheus or the API docs.

Run locally: uvicorn driftops.services.gateway.app:app --port 8080
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from driftops.config import ROOT, SPLITS_DIR, all_features, feature_lists, params
from driftops.data.io import read_frame
from driftops.model.registry import CHAMPION, promote
from driftops.services.gateway.jobs import JobRunner
from driftops.services.references import ACTIVE
from driftops.services.reset import reset as do_reset
from driftops.services.retrain.policy import PolicyState
from driftops.simulator.effects import apply_effects, reference_stats
from driftops.simulator.runner import generate
from driftops.simulator.scenarios import ScenarioError, available, load, validate
from driftops.store.control import ControlStore
from driftops.store.predictions import PredictionStore

log = logging.getLogger(__name__)
STATIC_DIR = Path(os.environ.get("FRONTEND_DIST", ROOT / "frontend" / "dist"))
RESULTS_DIR = ROOT / "results"
HEARTBEAT_STALE_S = 15.0
LIMITATIONS = [
    "The detectors only see feature drift. A change in who earns over 50K with no change in "
    "the features is invisible to them; only falling live F1 would show it.",
    "In simulation, true labels arrive instantly. In real use they arrive days or weeks later.",
    "Every scenario replays one pool of about 19,500 rows, so windows from different seeds "
    "are not independent.",
    "The validation slice is about 800 rows, where F1 varies by roughly +-0.03 from sampling "
    "alone; that is larger than the +0.01 promotion margin, which is why promoted models are "
    "checked again on live labels.",
    "All timings come from one laptop.",
    "One model with a fixed 13-feature schema.",
]


class ScenarioRequest(BaseModel):
    scenario: str = "sudden_concept_strong"
    seed: int = 200
    interval: float = Field(2.0, ge=0.0, le=60.0)
    strength: float | None = Field(None, ge=0.0, le=3.0)
    windows: int | None = Field(None, ge=1, le=200)


class DemoRequest(BaseModel):
    interval: float = Field(4.0, ge=0.5, le=30.0)
    seed: int = 200


class ResetRequest(BaseModel):
    confirm: bool = False


class Toggle(BaseModel):
    enabled: bool


class RecipeRequest(BaseModel):
    name: str


def _age(ts: float | None) -> float | None:
    return None if ts is None else round(time.time() - ts, 1)


def create_app(
    control: ControlStore,
    predictions: PredictionStore,
    registry_factory: Callable[[], Any],
    api_factory: Callable[[], Any],
    reference_dir: Path,
    static_dir: Path = STATIC_DIR,
    stream_poll: float = 0.5,
    frames_loader: Callable[[], dict[str, pd.DataFrame]] | None = None,
    stream_max_seconds: float | None = None,
) -> FastAPI:
    app = FastAPI(title="Drift monitoring gateway", version="1.0", docs_url="/api/docs")
    jobs = JobRunner(control, api_factory)
    app.state.jobs = jobs
    cache: dict[str, tuple[float, Any]] = {}

    def cached(key: str, ttl: float, fn: Callable[[], Any]) -> Any:
        hit = cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        value = fn()
        cache[key] = (time.time(), value)
        return value

    def default_frames() -> dict[str, pd.DataFrame]:
        return {
            name: read_frame(SPLITS_DIR / f"{name}.parquet")
            for name in ("reference", "production", "holdout")
        }

    def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
        data = cached("frames", 1e9, frames_loader or default_frames)
        return data["reference"], data["production"]

    def holdout() -> pd.DataFrame:
        return cached("frames", 1e9, frames_loader or default_frames)["holdout"]

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {"error": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content=detail)

    # ---- status ------------------------------------------------------------------------
    def serving() -> dict[str, Any]:
        try:
            info = api_factory().get("/model-info")
            return {"ok": True, **info}
        except Exception as exc:
            return {"ok": False, "error": f"The inference API is not answering ({exc})."}

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        state = PolicyState.from_dict(control.get("policy.state"))
        heartbeats = {}
        for worker in ("monitor", "retrain"):
            value, ts = control.get_with_ts(f"heartbeat.{worker}")
            age = _age(ts)
            alive = age is not None and age < HEARTBEAT_STALE_S
            heartbeats[worker] = {**(value or {}), "age_s": age, "alive": alive}
        latest = control.latest_window()
        return {
            "serving": serving(),
            "stage": state.stage,
            "policy": {k: v for k, v in state.as_dict().items() if k != "history"}
            | {"required": params()["policy"]},
            "progress": control.get("retrain.progress"),
            "heartbeats": heartbeats,
            "paused": bool(control.get("system.paused")),
            "auto_retrain": control.get("retrain.auto", True),
            "recipe": control.get("retrain.recipe") or params()["retrain"]["default_recipe"],
            "rows": predictions.max_id(),
            "labeled": predictions.count(labeled_only=True),
            "window_size": params()["monitor"]["window_size"],
            "latest_window": latest
            and {k: latest[k] for k in ("id", "severity", "n_agreeing", "n_applicable", "f1")},
            "reference": control.reference(control.get(ACTIVE)) if control.get(ACTIVE) else None,
            "job": control.get("traffic.job"),
            "demo": control.get("demo"),
            "last_event_id": control.last_event_id(),
            "features": {"numeric": feature_lists()[0], "categorical": feature_lists()[1]},
            "limitations": LIMITATIONS,
        }

    # ---- windows and explainers --------------------------------------------------------
    @app.get("/api/windows")
    def windows(after: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        return control.windows(after_id=after, limit=min(limit, 2000))

    @app.get("/api/windows/latest")
    def latest_window() -> dict[str, Any]:
        w = control.latest_window()
        if w is None:
            raise HTTPException(404, {"error": "No window analysed yet. Send some traffic."})
        return w

    @app.get("/api/windows/{window_id}")
    def window(window_id: int) -> dict[str, Any]:
        w = control.window(window_id)
        if w is None:
            raise HTTPException(404, {"error": f"Window {window_id} does not exist (yet)."})
        return w

    @app.get("/api/windows/{window_id}/features/{feature}")
    def feature(window_id: int, feature: str) -> dict[str, Any]:
        if feature not in all_features():
            raise HTTPException(
                404, {"error": f"Unknown feature '{feature}'.", "features": all_features()}
            )
        payload = control.feature_payload(window_id, feature)
        if payload is None:
            raise HTTPException(404, {"error": f"Window {window_id} has no data yet."})
        w = control.window(window_id)
        scores = {n: d["scores"].get(feature) for n, d in w["result"]["detectors"].items()}
        return {"window_id": window_id, "severity": w["severity"], "scores": scores, **payload}

    @app.get("/api/heatgrid")
    def heatgrid(last: int = 30) -> dict[str, Any]:
        rows = control.windows(after_id=max(0, control.next_window_id() - 1 - last), full=True)
        grid = []
        for w in rows:
            cells = {}
            for name, det in w["result"]["detectors"].items():
                for f, s in det["scores"].items():
                    cells.setdefault(f, {})[name] = {
                        "score": s["score"],
                        "flagged": s["flagged"],
                        "threshold": s["threshold"],
                    }
            grid.append({"window_id": w["id"], "severity": w["severity"], "cells": cells})
        return {
            "features": all_features(),
            "detectors": ["psi", "ks", "wasserstein"],
            "windows": grid,
        }

    # ---- events and SSE ----------------------------------------------------------------
    @app.get("/api/events")
    def events(after: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        return control.events(after_id=after, limit=min(limit, 1000))

    @app.get("/api/stream")
    async def stream(request: Request, after: int | None = None):
        last = after
        if last is None:
            header = request.headers.get("last-event-id")
            last = int(header) if header and header.isdigit() else control.last_event_id()

        async def gen():
            nonlocal last
            yield "retry: 2000\n\n"
            quiet = 0.0
            started = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                if stream_max_seconds and time.monotonic() - started > stream_max_seconds:
                    break
                newest = await asyncio.to_thread(control.last_event_id)
                if newest < last:  # the database was wiped while this stream was open
                    last = 0
                batch = await asyncio.to_thread(control.events, last, 100)
                for ev in batch:
                    last = ev["id"]
                    yield f"id: {ev['id']}\nevent: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
                if batch:
                    quiet = 0.0
                else:
                    quiet += stream_poll
                    if quiet >= 15:
                        yield ": keep-alive\n\n"
                        quiet = 0.0
                await asyncio.sleep(stream_poll)

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    # ---- performance -------------------------------------------------------------------
    @app.get("/api/performance")
    def performance() -> dict[str, Any]:
        ws = control.windows(limit=2000)
        markers = [
            {
                "type": e["type"],
                "window_id": e["window_id"],
                "caption": e["caption"],
                "payload": e["payload"],
            }
            for e in control.events(
                limit=1000,
                types=[
                    "retrain_triggered",
                    "promoted",
                    "kept",
                    "rolled_back",
                    "verify_passed",
                    "reset",
                    "demo_note",
                    "model_uploaded",
                ],
            )
        ]
        onset = [w["id"] for w in ws if (w.get("truth") or {}).get("drift_active")]
        return {
            "windows": [
                {
                    "id": w["id"],
                    "f1": w["f1"],
                    "labeled": w["labeled"],
                    "severity": w["severity"],
                    "model_versions": w["model_versions"],
                    "truth": w["truth"],
                }
                for w in ws
            ],
            "markers": markers,
            "true_onset_window": onset[0] if onset else None,
        }

    @app.get("/api/traffic")
    def traffic(seconds: float = 60.0) -> dict[str, Any]:
        stats = predictions.recent_stats(seconds)
        with predictions.connect() as conn:
            by_source = dict(
                conn.execute("SELECT source, COUNT(*) FROM predictions GROUP BY source").fetchall()
            )
            by_version = dict(
                conn.execute(
                    "SELECT model_version, COUNT(*) FROM predictions GROUP BY model_version"
                ).fetchall()
            )
            buckets = conn.execute(
                "SELECT CAST(ts / 5 AS INTEGER) * 5 AS t, COUNT(*), AVG(latency_ms)"
                " FROM predictions WHERE ts >= ? GROUP BY t ORDER BY t",
                (time.time() - 600,),
            ).fetchall()
        return {
            **stats,
            "window_s": seconds,
            "by_source": by_source,
            "by_model_version": by_version,
            "timeline": [{"t": t, "rows": n, "avg_latency_ms": a} for t, n, a in buckets],
            "job": control.get("traffic.job"),
        }

    # ---- models ------------------------------------------------------------------------
    def model_rows() -> list[dict[str, Any]]:
        reg = registry_factory()
        out = []
        for v in reg.versions():
            metrics = {}
            if v.run_id and hasattr(reg, "run_metrics"):
                try:
                    metrics = reg.run_metrics(v.run_id)
                except Exception:
                    metrics = {}
            out.append(
                {
                    "version": v.version,
                    "aliases": v.aliases,
                    "tags": v.tags,
                    "created_ms": v.created_ms,
                    "metrics": metrics,
                }
            )
        return out

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        try:
            rows = cached("models", 3.0, model_rows)
        except Exception as exc:
            raise HTTPException(
                503, {"error": f"The model registry is not answering ({exc})."}
            ) from exc
        history = control.events(
            limit=1000,
            types=["reference_set", "promoted", "rolled_back", "kept", "model_uploaded", "reset"],
        )
        return {
            "versions": rows,
            "history": history,
            "attempts": control.get("retrain.attempts", []),
        }

    @app.post("/api/models/upload")
    async def upload_model(file: UploadFile = File(...), serve: bool = Form(False)):
        import joblib

        data = await file.read()
        if len(data) > 200 * 1024 * 1024:
            raise HTTPException(413, {"error": "The file is larger than 200 MB."})
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp.write(data)
            path = tmp.name
        try:
            model = joblib.load(path)  # noqa: S301 - documented risk, shown in the UI
        except Exception as exc:
            raise HTTPException(
                422,
                {
                    "error": f"Could not read the file as joblib: {exc}",
                    "fix": "Save the pipeline with joblib.dump(pipe, path).",
                },
            ) from exc
        finally:
            os.unlink(path)
        ref, _ = frames()
        sample = ref[all_features()].head(20)
        problems = []
        if not hasattr(model, "predict_proba"):
            problems.append("It has no predict_proba method.")
        else:
            try:
                proba = np.asarray(model.predict_proba(sample))
                if proba.shape != (20, 2):
                    problems.append(f"predict_proba returned shape {proba.shape}, not (20, 2).")
                elif not np.all((proba >= 0) & (proba <= 1)):
                    problems.append("predict_proba returned values outside 0-1.")
            except Exception as exc:
                problems.append(
                    f"Scoring 20 sample rows failed: {exc}. The pipeline must accept the 13 raw "
                    "Adult columns (numeric and text), with its own preprocessing."
                )
        if problems:
            raise HTTPException(
                422, {"error": "The uploaded model was rejected.", "problems": problems}
            )
        hold = holdout().head(3000)
        from sklearn.metrics import f1_score

        pred = (model.predict_proba(hold[all_features()])[:, 1] >= 0.5).astype(int)
        f1 = float(f1_score(hold["income"], pred))
        from driftops.model.profile import build_profile

        reg = registry_factory()
        clf = getattr(model, "named_steps", {}).get("clf", model)
        version = reg.register(
            model,
            sample,
            {"source": "upload", "filename": file.filename or "upload"},
            {"holdout_f1": f1},
            build_profile(ref),
            {"role": "uploaded", "algorithm": type(clf).__name__},
        )
        served = None
        if serve:
            promote(reg, version)
            served = api_factory().reload()
        cache.pop("models", None)
        control.emit(
            "model_uploaded",
            f"Uploaded model registered as v{version} (holdout F1 {f1:.3f})"
            + (" and now serving." if serve else "."),
            version=version,
            holdout_f1=f1,
            served=bool(serve),
        )
        return {"version": version, "holdout_f1": round(f1, 4), "served": served}

    # ---- how drift is fixed -----------------------------------------------------------
    ref_cache: dict[int, pd.DataFrame] = {}

    def reference_frame(ref_id: int) -> pd.DataFrame | None:
        if ref_id not in ref_cache:
            row = control.reference(ref_id)
            if row is None or not (reference_dir / row["path"]).exists():
                return None
            ref_cache[ref_id] = read_frame(reference_dir / row["path"])
        return ref_cache[ref_id]

    def swap_effect(attempt: dict[str, Any]) -> dict[str, Any] | None:
        """PSI of the first window after promotion, against the old and the new reference."""
        new_id, old_id = attempt.get("new_reference_id"), attempt.get("old_reference_id")
        if not new_id or not old_id:
            return None
        after = next((w for w in control.windows(limit=2000) if w["reference_id"] == new_id), None)
        before = None
        for w in control.windows(limit=2000):
            if w["reference_id"] == old_id and w["id"] <= (
                attempt.get("promoted_after_window") or 0
            ):
                before = w
        if after is None:
            return {"pending": True, "message": "Waiting for the first window after the swap."}
        old_ref = reference_frame(old_id)
        if old_ref is None:
            return None
        rows = predictions.frame(after["start_id"], after["end_id"])
        from driftops.drift.detectors import PSIDetector

        versus_old = PSIDetector().score(old_ref, rows)
        full = control.window(after["id"])["result"]["detectors"]["psi"]["scores"]
        feats = sorted(all_features(), key=lambda f: versus_old[f].score, reverse=True)[:8]
        return {
            "window_id": after["id"],
            "severity_new_reference": after["severity"],
            "window_before": before and {"id": before["id"], "severity": before["severity"]},
            "features": [
                {
                    "feature": f,
                    "psi_old_reference": round(versus_old[f].score, 5),
                    "psi_new_reference": round(full[f]["score"], 5),
                }
                for f in feats
            ],
        }

    @app.get("/api/retraining")
    def retraining() -> dict[str, Any]:
        attempts = control.get("retrain.attempts", [])
        return {
            "attempts": [
                {
                    "index": i,
                    "window": a["window"],
                    "champion": a["champion"],
                    "challenger": a["challenger"],
                    "promote": a["promote"],
                    "gain": a["gain"],
                    "manual": a.get("manual", False),
                    "has_details": "details" in a,
                    "rolled_back": bool(
                        a.get("live_check")
                        and a["live_check"]["new_f1"] < a["live_check"]["old_f1"]
                    ),
                }
                for i, a in enumerate(attempts)
            ]
        }

    @app.get("/api/retraining/{index}")
    def retraining_attempt(index: int) -> dict[str, Any]:
        attempts = control.get("retrain.attempts", [])
        if not 0 <= index < len(attempts):
            raise HTTPException(
                404,
                {
                    "error": f"There is no retraining attempt {index + 1}.",
                    "fix": "Run the guided demo; the first attempt comes "
                    "a few windows after drift starts.",
                },
            )
        a = attempts[index]
        perf = [
            {
                "id": w["id"],
                "f1": w["f1"],
                "model_versions": w["model_versions"],
                "severity": w["severity"],
                "reference_id": w["reference_id"],
            }
            for w in control.windows(limit=2000)
        ]
        return {
            "index": index,
            "attempt": a,
            "swap": swap_effect(a) if a["promote"] else None,
            "windows": perf,
            "policy": params()["retrain"],
        }

    # ---- actions -----------------------------------------------------------------------
    @app.post("/api/actions/retrain")
    def retrain_now() -> dict[str, str]:
        control.set("request.retrain", True)
        control.emit("manual_request", "Manual retrain requested from the app.")
        return {"status": "requested"}

    @app.post("/api/actions/rollback")
    def rollback_now() -> dict[str, str]:
        if registry_factory().resolve("previous") is None:
            raise HTTPException(409, {"error": "Nothing to roll back to: no previous model."})
        control.set("request.rollback", True)
        control.emit("manual_request", "Manual rollback requested from the app.")
        return {"status": "requested"}

    @app.post("/api/actions/auto")
    def auto(body: Toggle) -> dict[str, bool]:
        control.set("retrain.auto", body.enabled)
        word = "on" if body.enabled else "off"
        control.emit("setting_changed", f"Automatic retraining turned {word}.")
        return {"auto_retrain": body.enabled}

    @app.post("/api/actions/recipe")
    def set_recipe(body: RecipeRequest) -> dict[str, str]:
        if body.name not in params()["retrain"]["recipes"]:
            raise HTTPException(
                422,
                {
                    "error": f"Unknown recipe '{body.name}'.",
                    "recipes": list(params()["retrain"]["recipes"]),
                },
            )
        control.set("retrain.recipe", body.name)
        return {"recipe": body.name}

    @app.post("/api/reset")
    def reset(body: ResetRequest) -> dict[str, Any]:
        if not body.confirm:
            raise HTTPException(
                400, {"error": "Reset needs confirmation.", "fix": 'Send {"confirm": true}.'}
            )
        jobs.stop()
        alive = []
        for worker in ("monitor", "retrain"):
            _, ts = control.get_with_ts(f"heartbeat.{worker}")
            if ts is not None and _age(ts) < HEARTBEAT_STALE_S:
                alive.append(worker)
        result = do_reset(
            control,
            predictions,
            registry_factory(),
            api_factory(),
            workers=tuple(alive),
            timeout=20,
        )
        if result["stragglers"]:
            log.warning("reset: workers did not confirm pause: %s", result["stragglers"])
        cache.pop("models", None)
        return result

    # ---- traffic -----------------------------------------------------------------------
    @app.get("/api/scenarios")
    def scenarios() -> list[dict[str, Any]]:
        out = []
        for name in available():
            sc = load(name)
            out.append(
                {
                    "name": sc.name,
                    "kind": sc.kind,
                    "description": sc.description,
                    "windows": sc.windows,
                    "onset": sc.onset,
                    "strength": sc.strength,
                    "effects": sc.effects,
                    "label_effects": sc.label_effects,
                }
            )
        return out

    def start_scenario(
        sc, seed: int, interval: float, windows: int | None, kind: str, on_window=None
    ):
        ref, pool = frames()
        size = params()["monitor"]["window_size"]
        total = windows or sc.windows
        gen = ((w, t.as_dict()) for w, t in generate(sc, ref, pool, seed, size, total))
        return jobs.start(
            kind,
            f"Scenario {sc.name}, seed {seed}",
            gen,
            total,
            interval,
            on_window=on_window,
            options={"scenario": sc.name, "seed": seed, "interval": interval},
        )

    @app.post("/api/traffic/scenario")
    def traffic_scenario(body: ScenarioRequest) -> dict[str, Any]:
        try:
            sc = load(body.scenario, body.strength)
        except ScenarioError as exc:
            raise HTTPException(404, {"error": str(exc)}) from exc
        try:
            job = start_scenario(sc, body.seed, body.interval, body.windows, "sim")
        except RuntimeError as exc:
            raise HTTPException(409, {"error": str(exc)}) from exc
        return job.as_dict()

    @app.post("/api/traffic/stop")
    def traffic_stop() -> dict[str, Any]:
        jobs.stop()
        return {"job": control.get("traffic.job")}

    @app.get("/api/traffic/job")
    def traffic_job() -> dict[str, Any]:
        return {"job": control.get("traffic.job"), "busy": jobs.busy}

    @app.post("/api/traffic/upload")
    async def traffic_upload(
        file: UploadFile = File(...),
        effects: str = Form("[]"),
        interval: float = Form(1.0),
    ) -> dict[str, Any]:
        raw = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(raw), skipinitialspace=True)
        except Exception as exc:
            raise HTTPException(422, {"error": f"Could not read the CSV: {exc}"}) from exc
        df.columns = [c.strip().lower().replace("-", "_") for c in df.columns]
        df = df.rename(columns={"class": "income"})
        missing = [c for c in all_features() if c not in df.columns]
        if missing:
            raise HTTPException(
                422,
                {
                    "error": "The CSV is missing columns.",
                    "missing": missing,
                    "expected": all_features(),
                },
            )
        if len(df) == 0:
            raise HTTPException(422, {"error": "The CSV has no rows."})
        numeric, categorical = feature_lists()
        for c in numeric:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        for c in categorical:
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
            df[c] = df[c].map(lambda v: np.nan if isinstance(v, str) and v.strip() == "?" else v)
        has_labels = "income" in df.columns
        if has_labels:
            lab = df["income"].astype(str).str.strip().str.rstrip(".")
            df["income"] = lab.map({">50K": 1, "<=50K": 0, "1": 1, "0": 0})
            if df["income"].isna().any():
                raise HTTPException(422, {"error": "Some income values are not 0/1 or >50K/<=50K."})
            df["income"] = df["income"].astype(int)
        try:
            eff = validate({"kind": "sudden", "effects": json.loads(effects)}).effects
        except (ScenarioError, json.JSONDecodeError) as exc:
            raise HTTPException(422, {"error": f"Drift settings are invalid: {exc}"}) from exc
        ref, _ = frames()
        stats = reference_stats(ref)
        rng = np.random.default_rng(0)
        size = params()["monitor"]["window_size"]
        chunks = [df.iloc[i : i + size].reset_index(drop=True) for i in range(0, len(df), size)]
        truth = {
            "drift_active": bool(eff),
            "intensity": 1.0 if eff else 0.0,
            "shifted_features": sorted({e["feature"] for e in eff}),
            "source": "upload",
        }
        gen = ((apply_effects(c, eff, 1.0, stats, rng), truth if eff else None) for c in chunks)
        try:
            job = jobs.start(
                "upload",
                f"Upload {file.filename}",
                gen,
                len(chunks),
                interval,
                send_labels=has_labels,
                options={"rows": len(df), "labels": has_labels},
            )
        except RuntimeError as exc:
            raise HTTPException(409, {"error": str(exc)}) from exc
        note = (
            None
            if len(df) % size == 0
            else (
                f"The last {len(df) % size} rows do not fill a {size}-row window, so they will be "
                "logged but not analysed until more rows arrive."
            )
        )
        return {**job.as_dict(), "rows": len(df), "labels": has_labels, "note": note}

    @app.post("/api/predict")
    def predict_one(record: dict[str, Any]) -> dict[str, Any]:
        try:
            return api_factory().predict_one(record)
        except Exception as exc:
            raise HTTPException(
                502,
                {
                    "error": "The model service is not answering, so this person was not scored. "
                    "It restarts on its own; if it stays down, run `docker compose ps` and "
                    "`docker compose logs inference`.",
                    "reason": str(exc),
                },
            ) from exc

    # ---- guided demo -------------------------------------------------------------------
    @app.post("/api/demo/start")
    def demo_start(body: DemoRequest) -> dict[str, Any]:
        sc = load("sudden_concept_strong")
        reset(ResetRequest(confirm=True))
        onset = sc.onset
        notes = {
            0: "Normal traffic. The model sees people like the ones it was trained on.",
            onset: "Data changed here: people are younger and better educated, and who earns "
            "over 50K has changed too. Watch the three methods react.",
        }

        def narrate(i: int, _truth) -> None:
            if i in notes:
                control.emit("demo_note", notes[i], step=i)
            control.set("demo", {"active": True, "step": i, "total": sc.windows})

        control.set("demo", {"active": True, "step": 0, "total": sc.windows})
        job = start_scenario(sc, body.seed, body.interval, None, "demo", narrate)
        return {"job": job.as_dict(), "scenario": sc.name, "onset_window": onset + 1}

    @app.post("/api/demo/stop")
    def demo_stop() -> dict[str, Any]:
        jobs.stop()
        control.set("demo", {"active": False})
        return {"status": "stopped"}

    # ---- results -----------------------------------------------------------------------
    @app.get("/api/results")
    def results() -> dict[str, Any]:
        path = RESULTS_DIR / "summary.json"
        if not path.exists():
            return {
                "available": False,
                "message": "No experiment results yet. Run "
                "`python -m driftops.experiments.run_all` and rebuild.",
            }
        return {"available": True, **json.loads(path.read_text(encoding="utf-8"))}

    @app.get("/api/calibration")
    def calibration() -> dict[str, Any]:
        from driftops.drift.detectors import load_thresholds

        return load_thresholds()

    # ---- optional Prometheus passthrough ------------------------------------------------
    @app.get("/api/prometheus")
    def prometheus(query: str = "up") -> dict[str, Any]:
        url = os.environ.get("PROMETHEUS_URL")
        if not url:
            return {"available": False, "message": "Prometheus is optional and not running."}
        import httpx

        try:
            r = httpx.get(f"{url}/api/v1/query", params={"query": query}, timeout=5)
            return {"available": True, **r.json()}
        except httpx.HTTPError as exc:
            return {"available": False, "message": f"Prometheus did not answer: {exc}"}

    # ---- static app with SPA fallback --------------------------------------------------
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, {"error": f"No API endpoint /{path}."})
        index = static_dir / "index.html"
        if not index.exists():
            return HTMLResponse(
                "<h1>The app is not built yet</h1><p>Run <code>npm run build</code> in "
                "<code>frontend</code>, or use <code>npm run dev</code>. The API is at "
                "<a href='/api/status'>/api/status</a>.</p>",
                status_code=200,
            )
        target = (static_dir / path).resolve()
        if path and target.is_file() and static_dir.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(index)

    return app


def _default_app() -> FastAPI:
    from driftops.model.registry import MlflowRegistry
    from driftops.services.api_client import InferenceClient
    from driftops.services.settings import settings

    s = settings()
    control = ControlStore(s.control_db)
    return create_app(
        control,
        PredictionStore(s.predictions_db),
        lambda: MlflowRegistry(s.model_name),
        lambda: InferenceClient(s.inference_url),
        s.reference_dir,
    )


def __getattr__(name: str) -> Any:
    if name == "app":
        return _default_app()
    raise AttributeError(name)


__all__ = ["create_app", "CHAMPION"]
