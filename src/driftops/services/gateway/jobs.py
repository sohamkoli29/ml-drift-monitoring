"""Background traffic jobs run by the gateway: scenario replays, the guided demo and CSV
uploads. One job at a time, on a thread, so the browser never needs a terminal.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from driftops.services.traffic import send_window
from driftops.store.control import ControlStore

log = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    kind: str
    title: str
    total_windows: int
    sent_windows: int = 0
    sent_rows: int = 0
    status: str = "running"  # running | done | stopped | failed
    message: str = ""
    started: float = field(default_factory=time.time)
    finished: float | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobRunner:
    def __init__(self, control: ControlStore, api_factory: Callable[[], Any]) -> None:
        self.control = control
        self.api_factory = api_factory
        self.job: Job | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(
        self,
        kind: str,
        title: str,
        windows: Iterator[tuple[pd.DataFrame, dict[str, Any] | None]],
        total: int,
        interval: float,
        send_labels: bool = True,
        on_window: Callable[[int, dict | None], None] | None = None,
        options: dict[str, Any] | None = None,
    ) -> Job:
        if self.busy:
            raise RuntimeError("Traffic is already being sent. Stop it first.")
        self._stop.clear()
        self.job = Job(uuid.uuid4().hex[:8], kind, title, total, options=options or {})
        self.control.set("traffic.job", self.job.as_dict())
        self._thread = threading.Thread(
            target=self._run, args=(windows, interval, send_labels, on_window), daemon=True
        )
        self._thread.start()
        return self.job

    def _run(self, windows, interval, send_labels, on_window) -> None:
        job = self.job
        api = self.api_factory()
        try:
            for i, (frame, truth) in enumerate(windows):
                if self._stop.is_set():
                    job.status = "stopped"
                    break
                if on_window:
                    on_window(i, truth)
                send_window(api, self.control, frame, truth, job.kind, send_labels)
                job.sent_windows += 1
                job.sent_rows += len(frame)
                job.message = f"Sent window {job.sent_windows} of {job.total_windows}."
                self.control.set("traffic.job", job.as_dict())
                if self._stop.wait(interval):
                    job.status = "stopped"
                    break
            else:
                job.status = "done"
        except Exception as exc:  # API down, bad data
            log.exception("traffic job failed")
            job.status = "failed"
            job.message = (
                f"Sending stopped because the model service did not answer ({exc}). "
                "Check `docker compose ps`, then send again."
            )
        job.finished = time.time()
        if job.status == "stopped":
            job.message = f"Stopped after {job.sent_windows} window(s)."
        elif job.status == "done":
            job.message = f"Finished: {job.sent_rows:,} rows in {job.sent_windows} window(s)."
        self.control.set("traffic.job", job.as_dict())

    def stop(self, wait: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=wait)
