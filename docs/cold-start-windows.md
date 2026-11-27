# Cold start on Windows (cmd)

From a fresh machine to the running app. Steps marked "optional" are not needed for the demo.

## 1. Install once

- Docker Desktop (WSL 2 backend), started and showing "Engine running".
- Git for Windows.
- Optional, for development and experiments: Python 3.10 and Node.js 20.

Give Docker Desktop at least 4 GB of memory (Settings > Resources). The first build needs
it; later starts do not.

## 2. Get the code

```bat
cd /d E:\Projects
git clone https://github.com/sohamkoli29/ml-drift-monitoring.git majorproject
cd majorproject
```

If you already have the folder, `cd /d E:\Projects\majorproject` is enough.

## 3. Start everything

```bat
docker compose up -d --build
```

What happens:

1. One image is built (Python dependencies, then the React app). Allow 5-10 minutes the
   first time; rebuilds reuse the cached layers.
2. `mlflow` starts and becomes healthy.
3. `bootstrap` downloads the Adult data into `.\data` if it is not there yet, trains and
   registers model v1 (about a minute), and records the first reference. It then exits:
   that is expected.
4. `inference`, `monitor`, `retrain` and `gateway` start.

Check:

```bat
docker compose ps
```

`gateway` and `inference` should be `healthy`, `bootstrap` should be `exited (0)`.

## 4. Open the app

http://localhost:8080. The header should say "Serving v1" with three green dots.

## 5. Run the demo

Press **Run the guided demo** on the Loop page. See [demo-script.md](demo-script.md).

## Stop, restart, wipe

```bat
docker compose stop
docker compose start
docker compose down
docker compose down -v
```

`stop` and `start` keep everything. `down` removes the containers but keeps the volumes.
`down -v` also deletes the volumes (prediction log, registry), so the next start retrains v1.
To return to a clean demo state without restarting anything, use the app's **Reset demo** button.

## If something goes wrong

| symptom | what to do |
|---|---|
| The build stops with an out-of-memory error | Raise Docker Desktop's memory to 4 GB or more, close other apps, and run the same command again: finished layers are cached |
| `bootstrap` exited with an error | `docker compose logs bootstrap`. A download error means OpenML was unreachable; it then tries a GitHub copy of the same file. If both fail, run `dvc repro` on the host (step 6) to fill `.\data`, then `docker compose up -d` |
| Port 8080 is in use | `set APP_PORT=8090` then `docker compose up -d` and open http://localhost:8090 |
| The header says "Model offline" | `docker compose logs inference`; it retries every 10 s until the registry answers |
| Red dots for monitor or retraining | `docker compose logs monitor retrain` |
| The app page says it is not built | Rebuild: `docker compose build --no-cache bootstrap` then `docker compose up -d` |

## 6. Optional: development setup

```bat
python --version
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements\dev.txt
pip install -e . --no-deps
dvc repro
pytest -q
```

`python --version` must print 3.10.x or 3.11.x. Then see the "Development" section of the README.
