"""Run the whole platform in one container, for single-container hosts such as
Hugging Face Spaces (free: 2 CPUs, 16 GB). Docker Compose stays the way to run it with
one container per service.

Starts the inference API, monitor, retrain worker and gateway as child processes,
restarts any that crash, and stops them all on SIGTERM. The model registry uses MLflow
directly on a SQLite file (no separate MLflow server). The gateway listens on $PORT.

Run: python -m driftops.services.allinone
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

PY = sys.executable


def commands(port: str) -> dict[str, list[str]]:
    return {
        "inference": [
            PY,
            "-m",
            "uvicorn",
            "driftops.services.inference.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8001",
            "--log-level",
            "warning",
        ],
        "monitor": [PY, "-m", "driftops.services.monitor.worker"],
        "retrain": [PY, "-m", "driftops.services.retrain.worker"],
        "gateway": [
            PY,
            "-m",
            "uvicorn",
            "driftops.services.gateway.app:app",
            "--host",
            "0.0.0.0",  # noqa: S104 - the host must reach the gateway
            "--port",
            port,
            "--log-level",
            "warning",
        ],  # noqa: S104
    }


def main() -> None:
    port = os.environ.get("PORT", "7860")
    os.environ.setdefault("INFERENCE_URL", "http://127.0.0.1:8001")
    print("allinone: making sure the first model and reference exist", flush=True)
    subprocess.run([PY, "-m", "driftops.services.bootstrap"], check=True)  # noqa: S603
    procs: dict[str, subprocess.Popen] = {}
    stopping = False

    def start(name: str) -> None:
        procs[name] = subprocess.Popen(commands(port)[name])  # noqa: S603
        print(f"allinone: started {name} (pid {procs[name].pid})", flush=True)

    def stop(*_) -> None:
        nonlocal stopping
        stopping = True
        for p in procs.values():
            p.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for name in commands(port):
        start(name)
        if name == "inference":
            time.sleep(3)  # let the API load the model before the workers call it
    print(f"allinone: app on port {port}", flush=True)
    while not stopping:
        time.sleep(2)
        for name, p in list(procs.items()):
            if p.poll() is not None and not stopping:
                print(f"allinone: {name} exited ({p.returncode}); restarting", flush=True)
                time.sleep(2)
                start(name)
    for p in procs.values():
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


if __name__ == "__main__":
    main()
