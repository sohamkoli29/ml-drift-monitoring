"""Return the whole system to a clean demo state.

Order matters (the first build raced here): pause the workers and wait until both say
they are paused, then clear the prediction log and run state (including window
numbering), point ``champion`` back at the first model, reload the API, restore the
first reference, and only then unpause.
"""

from __future__ import annotations

import time
from typing import Any

from driftops.model.registry import CHALLENGER, CHAMPION, PREVIOUS
from driftops.services.bootstrap import INITIAL_VERSION
from driftops.services.references import ACTIVE, INITIAL
from driftops.services.references import PREVIOUS as REF_PREVIOUS
from driftops.store.control import ControlStore
from driftops.store.predictions import PredictionStore

PAUSED = "system.paused"
KEEP = (INITIAL, INITIAL_VERSION)


def wait_for_pause(control: ControlStore, workers: tuple[str, ...], timeout: float) -> list[str]:
    """Wait until every worker has written a 'paused' heartbeat. Returns the stragglers."""
    since = time.time()
    deadline = since + timeout
    pending = list(workers)
    while pending and time.time() < deadline:
        still = []
        for w in pending:
            value, ts = control.get_with_ts(f"heartbeat.{w}")
            if not (value and value.get("status") == "paused" and ts and ts >= since - 0.01):
                still.append(w)
        pending = still
        if pending:
            time.sleep(0.25)
    return pending


def reset(
    control: ControlStore,
    predictions: PredictionStore,
    registry,
    api,
    workers: tuple[str, ...] = ("monitor", "retrain"),
    timeout: float = 20.0,
) -> dict[str, Any]:
    control.set(PAUSED, True)
    stragglers = wait_for_pause(control, workers, timeout) if workers else []
    initial_ref = control.get(INITIAL)
    initial_version = control.get(INITIAL_VERSION) or registry.resolve(CHAMPION)
    predictions.clear()
    control.clear_run_state(keep_keys=(*KEEP, PAUSED))
    if initial_ref is not None:
        control.set(ACTIVE, initial_ref)
    control.delete(REF_PREVIOUS)
    if initial_version is not None:
        registry.set_alias(CHAMPION, str(initial_version))
    registry.delete_alias(PREVIOUS)
    registry.delete_alias(CHALLENGER)
    reload = api.reload()
    control.emit(
        "reset",
        f"Reset done: the log is empty and model v{initial_version} is serving again.",
        model_version=initial_version,
        stragglers=stragglers,
    )
    control.set(PAUSED, False)
    return {"model_version": initial_version, "reload": reload, "stragglers": stragglers}
