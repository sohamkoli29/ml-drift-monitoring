"""Holds the serving model and swaps it atomically on reload."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from driftops.model.registry import CHAMPION, Registry

log = logging.getLogger(__name__)


@dataclass
class Loaded:
    model: Any
    version: str
    algorithm: str
    loaded_at: float


class ModelHolder:
    def __init__(self, registry_factory) -> None:
        self._registry_factory = registry_factory
        self._lock = threading.Lock()
        self._current: Loaded | None = None
        self.last_error: str | None = None

    @property
    def current(self) -> Loaded | None:
        return self._current

    def load_champion(self) -> Loaded:
        """Resolve the champion alias to a version number, then load that exact version."""
        registry: Registry = self._registry_factory()
        version = registry.resolve(CHAMPION)
        if version is None:
            raise RuntimeError(
                "The registry has no 'champion' model yet. Run `dvc repro` (or the bootstrap "
                "service in Docker) to train and register one."
            )
        model = registry.load(version)
        clf = getattr(model, "named_steps", {}).get("clf", model)
        loaded = Loaded(model, str(version), type(clf).__name__, time.time())
        with self._lock:
            self._current = loaded
        self.last_error = None
        log.info("Serving model version %s (%s)", loaded.version, loaded.algorithm)
        return loaded

    def try_load(self) -> bool:
        try:
            self.load_champion()
            return True
        except Exception as exc:  # registry down, missing alias, broken artifact
            self.last_error = str(exc)
            log.warning("Model not loaded: %s", exc)
            return False
