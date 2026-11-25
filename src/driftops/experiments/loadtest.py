"""Locust load test of the inference API, with and without the monitor and retrain
worker running beside it.

Starts its own API on port 8011 with a fresh prediction log, runs Locust headless for each
condition and writes results/loadtest.csv. Locust is not in the app image; install it from
requirements/extras.txt (a separate venv is fine) and point LOCUST_BIN at it.

Usage: python -m driftops.experiments.loadtest [--users 20] [--seconds 40]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request

from driftops.config import ROOT, SPLITS_DIR
from driftops.data.io import read_frame
from driftops.services.traffic import to_records

RESULTS = ROOT / "results"
LOCUSTFILE = ROOT / "loadtest" / "locustfile.py"
PORT = 8011


def wait_ready(url: str, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)  # noqa: S310 - local URL
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"{url} did not become ready")


def start(cmd: list[str], env: dict) -> subprocess.Popen:
    return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603


def run_condition(name: str, with_monitor: bool, users: int, seconds: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "PREDICTIONS_DB": f"{tmp}/p.db",
            "CONTROL_DB": f"{tmp}/c.db",
            "REFERENCE_DIR": f"{tmp}/refs",
            "INFERENCE_URL": f"http://127.0.0.1:{PORT}",
            "MONITOR_INTERVAL": "0.5",
            "RETRAIN_INTERVAL": "0.5",
        }
        procs = [
            start(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "driftops.services.inference.app:app",
                    "--port",
                    str(PORT),
                    "--log-level",
                    "warning",
                ],
                env,
            )
        ]
        try:
            wait_ready(f"http://127.0.0.1:{PORT}/health")
            if with_monitor:
                subprocess.run(
                    [sys.executable, "-m", "driftops.services.bootstrap"],
                    env=env,  # noqa: S603
                    check=True,
                    capture_output=True,
                )
                procs.append(start([sys.executable, "-m", "driftops.services.monitor.worker"], env))
                procs.append(start([sys.executable, "-m", "driftops.services.retrain.worker"], env))
                time.sleep(3)
            prefix = f"{tmp}/locust"
            locust = os.environ.get("LOCUST_BIN", "locust")
            subprocess.run(  # noqa: S603
                [
                    locust,
                    "-f",
                    str(LOCUSTFILE),
                    "--host",
                    f"http://127.0.0.1:{PORT}",
                    "--headless",
                    "-u",
                    str(users),
                    "-r",
                    str(max(1, users // 4)),
                    "-t",
                    f"{seconds}s",
                    "--csv",
                    prefix,
                    "--only-summary",
                ],
                check=True,
                capture_output=True,
            )
            with open(f"{prefix}_stats.csv", newline="") as fh:
                row = next(r for r in csv.DictReader(fh) if r["Name"] == "/predict")
            windows = 0
            if with_monitor:
                from driftops.store.control import ControlStore

                windows = len(ControlStore(f"{tmp}/c.db").windows())
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                p.wait(timeout=10)
    return {
        "condition": name,
        "users": users,
        "seconds": seconds,
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "rps": round(float(row["Requests/s"]), 1),
        "p50_ms": float(row["50%"]),
        "p95_ms": float(row["95%"]),
        "p99_ms": float(row["99%"]),
        "windows_analysed": windows,
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--seconds", type=int, default=40)
    args = parser.parse_args()
    pool = read_frame(SPLITS_DIR / "production.parquet").head(2000)
    LOCUSTFILE.with_name("records.json").write_text(json.dumps(to_records(pool)))
    rows = [
        run_condition("API only", False, args.users, args.seconds),
        run_condition("API + monitor + retrain worker", True, args.users, args.seconds),
    ]
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "loadtest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
