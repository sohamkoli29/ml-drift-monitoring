"""Thin wrapper over the MLflow 2.18 model registry, using aliases only (never stages).

Aliases: ``champion`` (serving), ``challenger`` (last candidate), ``previous`` (the
champion before the last promotion, used for rollback). Versions are passed to MLflow as
strings, and models are loaded by resolved version number so the reported version always
matches the loaded one.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from driftops.config import ROOT

CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS = "previous"


def tracking_uri() -> str:
    """MLFLOW_TRACKING_URI if set (Docker points it at the MLflow server), else a local
    SQLite file under state/."""
    env = os.environ.get("MLFLOW_TRACKING_URI")
    if env:
        return env
    state = ROOT / "state"
    state.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(state / 'mlflow.db').as_posix()}"


def ensure_experiment(name: str) -> None:
    """Create the experiment with artifacts under state/mlartifacts when running locally.

    Without this, a SQLite-backed run would write artifacts to ./mlruns in whatever folder
    the command was started from.
    """
    import mlflow

    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(name) is not None:
        return
    location = None
    if uri.startswith("sqlite:///"):
        # keep artifacts next to the SQLite file in use (state/ normally, tmp in tests)
        db_path = Path(uri[len("sqlite:///") :])
        location = (db_path.parent / "mlartifacts").resolve().as_uri()
    mlflow.create_experiment(name, artifact_location=location)


@dataclass
class VersionInfo:
    version: str
    run_id: str | None
    aliases: list[str]
    created_ms: int | None
    tags: dict[str, str]


class Registry(Protocol):
    def resolve(self, alias: str) -> str | None: ...
    def set_alias(self, alias: str, version: str) -> None: ...
    def delete_alias(self, alias: str) -> None: ...
    def load(self, version: str) -> Any: ...
    def versions(self) -> list[VersionInfo]: ...


class MlflowRegistry:
    def __init__(self, name: str, uri: str | None = None) -> None:
        import mlflow
        from mlflow import MlflowClient

        self.name = name
        self.uri = uri or tracking_uri()
        mlflow.set_tracking_uri(self.uri)
        mlflow.set_registry_uri(self.uri)
        self.client = MlflowClient(tracking_uri=self.uri, registry_uri=self.uri)

    def resolve(self, alias: str) -> str | None:
        from mlflow.exceptions import MlflowException

        try:
            return str(self.client.get_model_version_by_alias(self.name, alias).version)
        except MlflowException:
            return None

    def set_alias(self, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.name, alias, str(version))

    def delete_alias(self, alias: str) -> None:
        from mlflow.exceptions import MlflowException

        with contextlib.suppress(MlflowException):
            self.client.delete_registered_model_alias(self.name, alias)

    def load(self, version: str) -> Any:
        import mlflow.sklearn

        return mlflow.sklearn.load_model(f"models:/{self.name}/{version}")

    def versions(self) -> list[VersionInfo]:
        found = self.client.search_model_versions(f"name='{self.name}'")
        # search_model_versions does not fill in aliases in MLflow 2.18; read them from
        # the registered model instead.
        alias_map: dict[str, list[str]] = {}
        if found:
            for alias, ver in (self.client.get_registered_model(self.name).aliases or {}).items():
                alias_map.setdefault(str(ver), []).append(alias)
        out = [
            VersionInfo(
                version=str(v.version),
                run_id=v.run_id,
                aliases=sorted(alias_map.get(str(v.version), [])),
                created_ms=v.creation_timestamp,
                tags=dict(v.tags or {}),
            )
            for v in found
        ]
        return sorted(out, key=lambda v: int(v.version))

    def register(self, model, x_sample, run_params, metrics, profile, tags) -> str:
        from driftops.model.train import log_and_register

        version, _ = log_and_register(model, x_sample, run_params, metrics, profile, tags)
        return version

    def run_metrics(self, run_id: str) -> dict[str, float]:
        return dict(self.client.get_run(run_id).data.metrics)


def promote(registry: Registry, new_version: str) -> str | None:
    """Make ``new_version`` the champion; the old champion becomes ``previous``."""
    old = registry.resolve(CHAMPION)
    if old is not None and old != str(new_version):
        registry.set_alias(PREVIOUS, old)
    registry.set_alias(CHAMPION, str(new_version))
    return old


def rollback(registry: Registry) -> str:
    """Point ``champion`` back at ``previous``. Raises if there is nothing to roll back to."""
    prev = registry.resolve(PREVIOUS)
    if prev is None:
        raise RuntimeError("No previous model to roll back to. Promote a model first.")
    current = registry.resolve(CHAMPION)
    registry.set_alias(CHAMPION, prev)
    registry.delete_alias(PREVIOUS)
    if current is not None:
        registry.set_alias(CHALLENGER, current)
    return prev
