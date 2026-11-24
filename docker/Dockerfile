# syntax=docker/dockerfile:1.6
# One image for every service (gateway, inference, monitor, retrain, MLflow, bootstrap).
# Build it once: `docker compose up -d --build`. Pip and npm caches persist between builds.

FROM node:20-alpine AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.10-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DRIFTOPS_ROOT=/app
WORKDIR /app
# Dependencies first, so code changes do not reinstall them.
COPY requirements/base.txt requirements/base.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements/base.txt
COPY pyproject.toml README.md params.yaml ./
COPY src ./src
COPY config ./config
COPY results ./results
RUN pip install --no-deps --no-build-isolation . && mkdir -p /state /app/data
COPY --from=frontend /fe/dist ./frontend/dist
EXPOSE 8080
CMD ["uvicorn", "driftops.services.gateway.app:app", "--host", "0.0.0.0", "--port", "8080"]
