# Single-container image for Hugging Face Spaces (Docker SDK, free CPU hardware).
# The Space repo needs this file at its root as `Dockerfile`; see docs/deploy-huggingface.md.
# Data is downloaded and model v1 is trained while the image builds, so the app starts
# in seconds. A restart returns to this clean state (v1, empty log).

FROM node:20-alpine AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.10-slim
RUN useradd -m -u 1000 user
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/user \
    DRIFTOPS_ROOT=/app \
    DRIFTOPS_DATA_DIR=/app/data \
    DRIFTOPS_STATE_DIR=/app/state \
    MLFLOW_TRACKING_URI=sqlite:////app/state/mlflow.db \
    PREDICTIONS_DB=/app/state/predictions.db \
    CONTROL_DB=/app/state/control.db \
    REFERENCE_DIR=/app/state/references \
    INFERENCE_URL=http://127.0.0.1:8001 \
    MONITOR_INTERVAL=1 \
    RETRAIN_INTERVAL=1 \
    PORT=7860
WORKDIR /app
COPY requirements/base.txt requirements/base.txt
RUN pip install --no-cache-dir -r requirements/base.txt
COPY --chown=user pyproject.toml params.yaml ./
COPY --chown=user README.md ./README.md
COPY --chown=user src ./src
COPY --chown=user config ./config
COPY --chown=user results ./results
RUN pip install --no-cache-dir --no-deps . && mkdir -p /app/data /app/state && chown -R user /app
COPY --from=frontend --chown=user /fe/dist ./frontend/dist
USER user
# download the data, train and register v1, record the first reference
RUN python -m driftops.services.bootstrap
EXPOSE 7860
CMD ["python", "-m", "driftops.services.allinone"]
