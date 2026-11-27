"""Control database shared by the monitor, the retrain worker and the gateway.

Tables
  windows          one row per analysed 1,000-row window (summary + full result JSON)
  window_features  explainer payload per window and feature
  references       every reference the monitor has compared against
  events           append-only log of everything the loop did; drives the live UI
  kv               small state: cursors, policy state, heartbeats, pause flag

All writes are short transactions, so the three processes can share one file in WAL mode.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    id           INTEGER PRIMARY KEY,
    ts           REAL NOT NULL,
    start_id     INTEGER NOT NULL,
    end_id       INTEGER NOT NULL,
    reference_id INTEGER NOT NULL,
    severity     TEXT NOT NULL,
    n_agreeing   INTEGER NOT NULL,
    n_applicable INTEGER NOT NULL,
    model_versions TEXT NOT NULL,
    result       TEXT NOT NULL,
    truth        TEXT,
    f1           REAL,
    labeled      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS window_features (
    window_id INTEGER NOT NULL,
    feature   TEXT NOT NULL,
    payload   TEXT NOT NULL,
    PRIMARY KEY (window_id, feature)
);
CREATE TABLE IF NOT EXISTS reference_sets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL NOT NULL,
    kind          TEXT NOT NULL,
    path          TEXT NOT NULL,
    rows          INTEGER NOT NULL,
    model_version TEXT,
    note          TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    type      TEXT NOT NULL,
    window_id INTEGER,
    caption   TEXT NOT NULL,
    payload   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    ts    REAL NOT NULL
);
"""


class ControlStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            yield conn
        finally:
            conn.close()

    # kv ---------------------------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def get_with_ts(self, key: str) -> tuple[Any, float | None]:
        with self.connect() as conn:
            row = conn.execute("SELECT value, ts FROM kv WHERE key = ?", (key,)).fetchone()
        return (json.loads(row["value"]), row["ts"]) if row else (None, None)

    def set(self, key: str, value: Any) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO kv (key, value, ts) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, ts = excluded.ts",
                (key, json.dumps(value), time.time()),
            )

    def delete(self, key: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM kv WHERE key = ?", (key,))

    def pop(self, key: str) -> Any:
        value = self.get(key)
        if value is not None:
            self.delete(key)
        return value

    def heartbeat(self, worker: str, status: str = "ok", **extra: Any) -> None:
        self.set(f"heartbeat.{worker}", {"status": status, **extra})

    # events -----------------------------------------------------------------------------
    def emit(self, type_: str, caption: str, window_id: int | None = None, **payload: Any) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO events (ts, type, window_id, caption, payload) VALUES (?,?,?,?,?)",
                (time.time(), type_, window_id, caption, json.dumps(payload, default=str)),
            )
            return int(cur.lastrowid)

    def events(self, after_id: int = 0, limit: int = 200, types: list[str] | None = None):
        sql = "SELECT * FROM events WHERE id > ?"
        args: list[Any] = [after_id]
        if types:
            sql += f" AND type IN ({','.join('?' * len(types))})"
            args += types
        sql += " ORDER BY id LIMIT ?"
        args.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "type": r["type"],
                "window_id": r["window_id"],
                "caption": r["caption"],
                "payload": json.loads(r["payload"]),
            }
            for r in rows
        ]

    def last_event_id(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0])

    # windows ----------------------------------------------------------------------------
    def next_window_id(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM windows").fetchone()[0]) + 1

    def save_window(
        self,
        window_id: int,
        start_id: int,
        end_id: int,
        reference_id: int,
        result: dict[str, Any],
        model_versions: list[str],
        payloads: dict[str, dict[str, Any]],
        truth: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO windows (id, ts, start_id, end_id, reference_id, severity,"
                " n_agreeing, n_applicable, model_versions, result, truth)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    window_id,
                    time.time(),
                    start_id,
                    end_id,
                    reference_id,
                    result["severity"],
                    result["n_agreeing"],
                    result["n_applicable"],
                    json.dumps(model_versions),
                    json.dumps(result),
                    json.dumps(truth) if truth else None,
                ),
            )
            conn.executemany(
                "INSERT INTO window_features (window_id, feature, payload) VALUES (?,?,?)",
                [(window_id, f, json.dumps(p)) for f, p in payloads.items()],
            )
            conn.execute("COMMIT")

    def set_window_f1(self, window_id: int, f1: float | None, labeled: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE windows SET f1 = ?, labeled = ? WHERE id = ?", (f1, labeled, window_id)
            )

    def _window_row(self, r: sqlite3.Row, full: bool) -> dict[str, Any]:
        out = {
            "id": r["id"],
            "ts": r["ts"],
            "start_id": r["start_id"],
            "end_id": r["end_id"],
            "reference_id": r["reference_id"],
            "severity": r["severity"],
            "n_agreeing": r["n_agreeing"],
            "n_applicable": r["n_applicable"],
            "model_versions": json.loads(r["model_versions"]),
            "f1": r["f1"],
            "labeled": r["labeled"],
            "truth": json.loads(r["truth"]) if r["truth"] else None,
        }
        result = json.loads(r["result"])
        if full:
            out["result"] = result
        else:
            out["levels"] = {n: d["level"] for n, d in result["detectors"].items()}
            out["agreeing"] = result["agreeing"]
            out["applicable"] = result["applicable"]
            out["top_features"] = result["top_features"]
            out["prediction_psi"] = result.get("prediction_psi")
        return out

    def windows(self, after_id: int = 0, limit: int = 500, full: bool = False):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM windows WHERE id > ? ORDER BY id LIMIT ?", (after_id, limit)
            ).fetchall()
        return [self._window_row(r, full) for r in rows]

    def window(self, window_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM windows WHERE id = ?", (window_id,)).fetchone()
        return self._window_row(r, True) if r else None

    def latest_window(self) -> dict[str, Any] | None:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM windows ORDER BY id DESC LIMIT 1").fetchone()
        return self._window_row(r, True) if r else None

    def feature_payload(self, window_id: int, feature: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT payload FROM window_features WHERE window_id = ? AND feature = ?",
                (window_id, feature),
            ).fetchone()
        return json.loads(r["payload"]) if r else None

    # references -------------------------------------------------------------------------
    def add_reference(
        self, kind: str, path: str, rows: int, model_version: str | None, note: str = ""
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO reference_sets (ts, kind, path, rows, model_version, note)"
                " VALUES (?,?,?,?,?,?)",
                (time.time(), kind, path, rows, model_version, note),
            )
            return int(cur.lastrowid)

    def reference(self, ref_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM reference_sets WHERE id = ?", (ref_id,)).fetchone()
        return dict(r) if r else None

    def references(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM reference_sets ORDER BY id")]

    # reset ------------------------------------------------------------------------------
    def clear_run_state(self, keep_keys: tuple[str, ...] = ()) -> None:
        """Delete windows, payloads, events and run state. References are kept."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM windows")
            conn.execute("DELETE FROM window_features")
            # Event ids keep increasing across resets: open pages and live streams track
            # the last id they saw, so restarting at 1 would make them ignore new events.
            conn.execute("DELETE FROM events")
            if keep_keys:
                marks = ",".join("?" * len(keep_keys))
                conn.execute(f"DELETE FROM kv WHERE key NOT IN ({marks})", keep_keys)
            else:
                conn.execute("DELETE FROM kv")
            conn.execute("COMMIT")
