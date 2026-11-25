"""Run the real monitor + retrain worker in one process, without HTTP or MLflow.

Used by the recovery experiment. The inference API is replaced by ``LocalApi`` (same
logging into a PredictionStore) and MLflow by ``InMemoryRegistry``; the monitor, policy,
challenger training, validation, promotion, live check and rollback are the real code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from driftops.config import all_features
from driftops.model.registry import CHAMPION
from driftops.services.bootstrap import ensure_initial_reference
from driftops.services.monitor.worker import MonitorWorker
from driftops.services.references import ReferenceCache
from driftops.services.retrain.worker import RetrainWorker
from driftops.services.traffic import send_window
from driftops.store.control import ControlStore
from driftops.store.predictions import LoggedPrediction, PredictionStore


class InMemoryRegistry:
    def __init__(self, first_model: Any) -> None:
        self.models: dict[str, Any] = {"1": first_model}
        self.aliases: dict[str, str] = {CHAMPION: "1"}

    def resolve(self, alias: str) -> str | None:
        return self.aliases.get(alias)

    def set_alias(self, alias: str, version: str) -> None:
        self.aliases[alias] = str(version)

    def delete_alias(self, alias: str) -> None:
        self.aliases.pop(alias, None)

    def load(self, version: str) -> Any:
        return self.models[str(version)]

    def versions(self) -> list:
        return []

    def register(self, model, x_sample, run_params, metrics, profile, tags) -> str:
        version = str(len(self.models) + 1)
        self.models[version] = model
        return version


class LocalApi:
    """Scores with the registry's champion and logs exactly like the inference API."""

    def __init__(self, registry: InMemoryRegistry, store: PredictionStore) -> None:
        self.registry = registry
        self.store = store
        self.reload()

    def reload(self) -> dict[str, Any]:
        self.version = self.registry.resolve(CHAMPION)
        self.model = self.registry.load(self.version)
        return {"model_version": self.version}

    def predict_batch(self, records: list[dict], source: str = "sim") -> dict[str, Any]:
        frame = pd.DataFrame(records, columns=all_features())
        for c in frame.columns:
            if frame[c].dtype == object:
                frame[c] = frame[c].where(frame[c].notna(), float("nan"))
        proba = self.model.predict_proba(frame)[:, 1]
        rows = [
            LoggedPrediction(r, int(p >= 0.5), float(p), self.version, 0.0, source)
            for r, p in zip(records, proba, strict=True)
        ]
        return {"first_log_id": self.store.insert_many(rows), "model_version": self.version}

    def labels(self, first_log_id: int, labels: list[int]) -> dict[str, int]:
        n = self.store.set_labels((first_log_id + i, v) for i, v in enumerate(labels))
        return {"updated": n}


def run_loop(
    windows,
    base_reference: pd.DataFrame,
    first_model: Any,
    workdir: Path,
    recipe: str | None = None,
    auto: bool = True,
) -> tuple[ControlStore, InMemoryRegistry]:
    """Feed (window, truth) pairs through the full loop; return the control store."""
    registry = InMemoryRegistry(first_model)
    predictions = PredictionStore(workdir / "predictions.db")
    control = ControlStore(workdir / "control.db")
    api = LocalApi(registry, predictions)
    ensure_initial_reference(control, registry, workdir / "refs", frame=base_reference)
    control.set("retrain.auto", auto)
    if recipe:
        control.set("retrain.recipe", recipe)
    monitor = MonitorWorker(
        predictions, control, ReferenceCache(control, workdir / "refs"), store_payloads=False
    )
    retrain = RetrainWorker(predictions, control, registry, api, base_reference, workdir / "refs")
    for window, truth in windows:
        send_window(api, control, window, truth)
        monitor.tick()
        retrain.tick()
        retrain.tick()  # a second pass handles training as soon as labels allow
    return control, registry
