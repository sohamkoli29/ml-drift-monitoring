"""Monitor worker: slice the prediction log into 1,000-row windows and analyse each one.

For every full window it runs the three detectors against the active reference, works
out severity, agreement and the top changed features, stores the explainer data for the
animations, and emits an event. It also keeps each recent window's live F1 up to date as
labels arrive, and exports Prometheus gauges.

Restart-safe: the cursor (last analysed prediction id) lives in the control DB.

Run: python -m driftops.services.monitor.worker
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from driftops.config import params
from driftops.drift.analysis import analyse_window
from driftops.drift.binning import numeric_bins
from driftops.drift.detectors import PSIDetector, default_detectors, psi_value
from driftops.drift.explainer_data import window_payloads
from driftops.services.references import ReferenceCache
from driftops.store.control import ControlStore
from driftops.store.predictions import PredictionStore

log = logging.getLogger(__name__)
CURSOR = "monitor.cursor"
PAUSED = "system.paused"
F1_REFRESH_WINDOWS = 30

CAPTIONS = {
    "none": "Window {w}: nothing unusual. All three methods are quiet.",
    "medium": "Window {w}: the data changed a little ({top}). {agree} of {app} methods agree.",
    "high": "Window {w}: the data changed a lot ({top}). {agree} of {app} methods agree.",
}


class Gauges:
    """Prometheus gauges; created lazily so tests never register global metrics."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            return
        from prometheus_client import Gauge

        self.psi = Gauge("drift_psi", "PSI per feature, latest window", ["feature"])
        self.score = Gauge("drift_score", "Detector score per feature", ["detector", "feature"])
        self.severity = Gauge("drift_window_severity", "0 none, 1 medium, 2 high")
        self.agreeing = Gauge("drift_detectors_agreeing", "Detectors at medium or worse")
        self.window = Gauge("drift_window_id", "Latest analysed window")
        self.f1 = Gauge("live_f1", "Live F1 of the latest labelled window")

    def update(self, window_id: int, result: dict[str, Any]) -> None:
        if not self.enabled:
            return
        for name, det in result["detectors"].items():
            for feat, s in det["scores"].items():
                self.score.labels(name, feat).set(s["score"])
                if name == "psi":
                    self.psi.labels(feat).set(s["score"])
        self.severity.set(("none", "medium", "high").index(result["severity"]))
        self.agreeing.set(result["n_agreeing"])
        self.window.set(window_id)


def prediction_psi(reference_proba: np.ndarray | None, current_proba: np.ndarray) -> dict | None:
    """PSI of the model's output probabilities. Shown in the app; it does not vote."""
    if reference_proba is None or len(reference_proba) == 0:
        return None
    bins = numeric_bins(reference_proba, 10)
    value, _ = psi_value(bins.shares(reference_proba), bins.shares(current_proba))
    return {"value": round(value, 5), "flagged": value >= PSIDetector().flag}


class MonitorWorker:
    def __init__(
        self,
        predictions: PredictionStore,
        control: ControlStore,
        references: ReferenceCache,
        detectors: list | None = None,
        window_size: int | None = None,
        export_metrics: bool = False,
        store_payloads: bool = True,
    ) -> None:
        self.predictions = predictions
        self.control = control
        self.references = references
        self.detectors = detectors or default_detectors()
        self.size = window_size or params()["monitor"]["window_size"]
        self.gauges = Gauges(export_metrics)
        self.store_payloads = store_payloads

    def tick(self) -> int:
        """Analyse every complete window that is waiting. Returns how many were analysed."""
        if self.control.get(PAUSED):
            self.control.heartbeat("monitor", "paused")
            return 0
        ref_id, reference = self.references.get()
        if reference is None:
            self.control.heartbeat("monitor", "waiting", reason="no reference yet")
            return 0
        done = 0
        while True:
            cursor = int(self.control.get(CURSOR, 0))
            if self.predictions.max_id() - cursor < self.size:
                break
            self.analyse(cursor + 1, cursor + self.size, ref_id, reference)
            self.control.set(CURSOR, cursor + self.size)
            done += 1
            if self.control.get(PAUSED):
                break
        self.refresh_f1()
        self.control.heartbeat("monitor", "ok", cursor=int(self.control.get(CURSOR, 0)))
        return done

    def analyse(self, start: int, end: int, ref_id: int, reference) -> int:
        window = self.predictions.frame(start, end)
        window_id = self.control.next_window_id()
        result = analyse_window(reference, window, self.detectors)
        ref_proba = reference["probability"].to_numpy() if "probability" in reference else None
        result["prediction_psi"] = prediction_psi(ref_proba, window["probability"].to_numpy())
        payloads = window_payloads(reference, window, self.detectors) if self.store_payloads else {}
        versions = sorted(window["model_version"].astype(str).unique().tolist())
        truth = self.control.pop(f"truth.{start}")
        self.control.save_window(window_id, start, end, ref_id, result, versions, payloads, truth)
        top = ", ".join(t["feature"].replace("_", " ") for t in result["top_features"][:2])
        caption = CAPTIONS[result["severity"]].format(
            w=window_id, top=top, agree=result["n_agreeing"], app=result["n_applicable"] or 3
        )
        self.control.emit(
            "window_analysed",
            caption,
            window_id,
            severity=result["severity"],
            agreeing=result["agreeing"],
            applicable=result["applicable"],
            levels={n: d["level"] for n, d in result["detectors"].items()},
            top_features=[t["feature"] for t in result["top_features"]],
        )
        self.gauges.update(window_id, result)
        log.info("window %s rows %s-%s severity %s", window_id, start, end, result["severity"])
        return window_id

    def refresh_f1(self) -> None:
        """Recompute live F1 for recent windows whose labels may have arrived since."""
        for w in self.control.windows(
            after_id=max(0, self.control.next_window_id() - 1 - F1_REFRESH_WINDOWS)
        ):
            if w["labeled"] >= w["end_id"] - w["start_id"] + 1:
                continue
            rows = self.predictions.frame(w["start_id"], w["end_id"], labeled_only=True)
            if rows.empty:
                continue
            f1 = float(f1_score(rows["label"].astype(int), rows["prediction"].astype(int)))
            self.control.set_window_f1(w["id"], round(f1, 5), len(rows))
            if self.gauges.enabled:
                self.gauges.f1.set(f1)


def main() -> None:
    from driftops.services.settings import settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s monitor %(message)s")
    s = settings()
    control = ControlStore(s.control_db)
    worker = MonitorWorker(
        PredictionStore(s.predictions_db),
        control,
        ReferenceCache(control, s.reference_dir),
        export_metrics=True,
    )
    from prometheus_client import start_http_server

    start_http_server(9101)
    log.info("monitor started; metrics on :9101")
    while True:
        try:
            worker.tick()
        except Exception:
            log.exception("monitor tick failed; retrying")
            control.heartbeat("monitor", "error")
        time.sleep(s.monitor_interval)


if __name__ == "__main__":
    main()
