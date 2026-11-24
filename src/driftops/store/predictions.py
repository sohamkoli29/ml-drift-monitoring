"""Prediction log in SQLite (WAL mode).

Every prediction is one row: features (JSON), prediction, probability, model version,
latency and a nullable label that arrives later through /labels. Readers (monitor,
retrain worker, gateway) open the same file read-mostly; WAL lets them read while the
API writes.

Keep this file on a Docker *named volume*, not a Windows bind mount: SQLite locking is
unreliable across the Docker Desktop file-sharing layer.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL    NOT NULL,
    features      TEXT    NOT NULL,
    prediction    INTEGER NOT NULL,
    probability   REAL    NOT NULL,
    model_version TEXT    NOT NULL,
    latency_ms    REAL    NOT NULL,
    source        TEXT    NOT NULL DEFAULT 'api',
    label         INTEGER,
    label_ts      REAL
);
CREATE INDEX IF NOT EXISTS idx_predictions_labeled ON predictions(id) WHERE label IS NOT NULL;
"""


@dataclass
class LoggedPrediction:
    features: dict[str, Any]
    prediction: int
    probability: float
    model_version: str
    latency_ms: float
    source: str = "api"


def _clean(value: Any) -> Any:
    """JSON has no NaN; store missing values as null."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


class PredictionStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            yield conn
        finally:
            conn.close()

    # writes -----------------------------------------------------------------------------
    def insert_many(self, rows: Sequence[LoggedPrediction]) -> int:
        """Insert rows in one transaction. Returns the id of the first inserted row."""
        if not rows:
            raise ValueError("Nothing to log: the batch is empty.")
        now = time.time()
        payload = [
            (
                now,
                json.dumps({k: _clean(v) for k, v in r.features.items()}),
                int(r.prediction),
                float(r.probability),
                str(r.model_version),
                float(r.latency_ms),
                r.source,
            )
            for r in rows
        ]
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("SELECT COALESCE(MAX(id), 0) FROM predictions")
            before = cur.fetchone()[0]
            conn.executemany(
                "INSERT INTO predictions (ts, features, prediction, probability, model_version,"
                " latency_ms, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
                payload,
            )
            first = conn.execute(
                "SELECT MIN(id) FROM predictions WHERE id > ?", (before,)
            ).fetchone()[0]
            conn.execute("COMMIT")
        return int(first)

    def set_labels(self, items: Iterable[tuple[int, int]]) -> int:
        """Attach ground-truth labels. Returns how many rows were updated."""
        now = time.time()
        data = [(int(label), now, int(log_id)) for log_id, label in items]
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            before = conn.total_changes
            conn.executemany("UPDATE predictions SET label = ?, label_ts = ? WHERE id = ?", data)
            changed = conn.total_changes - before
            conn.execute("COMMIT")
        return changed

    def clear(self) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM predictions")
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions'")

    # reads ------------------------------------------------------------------------------
    def max_id(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM predictions").fetchone()[0])

    def count(self, labeled_only: bool = False, since_id: int = 0) -> int:
        sql = "SELECT COUNT(*) FROM predictions WHERE id > ?"
        if labeled_only:
            sql += " AND label IS NOT NULL"
        with self.connect() as conn:
            return int(conn.execute(sql, (since_id,)).fetchone()[0])

    def frame(
        self, start_id: int = 1, end_id: int | None = None, labeled_only: bool = False
    ) -> pd.DataFrame:
        """Rows with start_id <= id <= end_id as a DataFrame with one column per feature."""
        sql = (
            "SELECT id, ts, features, prediction, probability, model_version, latency_ms,"
            " source, label FROM predictions WHERE id >= ?"
        )
        args: list[Any] = [start_id]
        if end_id is not None:
            sql += " AND id <= ?"
            args.append(end_id)
        if labeled_only:
            sql += " AND label IS NOT NULL"
        sql += " ORDER BY id"
        with self.connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        cols = ["id", "ts", "features", "prediction", "probability", "model_version"]
        cols += ["latency_ms", "source", "label"]
        meta = pd.DataFrame(rows, columns=cols)
        if meta.empty:
            return meta.drop(columns=["features"])
        feats = pd.DataFrame([json.loads(f) for f in meta.pop("features")])
        return pd.concat([meta.reset_index(drop=True), feats], axis=1)

    def recent_stats(self, seconds: float = 60.0) -> dict[str, Any]:
        """Request rate and latency percentiles over the last ``seconds``."""
        since = time.time() - seconds
        with self.connect() as conn:
            lat = [
                r[0]
                for r in conn.execute(
                    "SELECT latency_ms FROM predictions WHERE ts >= ? ORDER BY latency_ms",
                    (since,),
                )
            ]
        if not lat:
            return {"rows": 0, "rows_per_s": 0.0, "p50_ms": None, "p95_ms": None, "p99_ms": None}

        def pct(q: float) -> float:
            return float(lat[min(len(lat) - 1, int(q * len(lat)))])

        return {
            "rows": len(lat),
            "rows_per_s": len(lat) / seconds,
            "p50_ms": pct(0.50),
            "p95_ms": pct(0.95),
            "p99_ms": pct(0.99),
        }
