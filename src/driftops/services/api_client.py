"""Tiny HTTP client for the inference API, used by the workers and the gateway."""

from __future__ import annotations

from typing import Any

import httpx


class InferenceClient:
    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, json: Any = None) -> dict[str, Any]:
        r = httpx.post(f"{self.base_url}{path}", json=json, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def reload(self) -> dict[str, Any]:
        try:
            return self._post("/reload")
        except httpx.HTTPError as exc:
            return {"error": f"Reload failed: {exc}. The API will pick it up on restart."}

    def predict_batch(self, records: list[dict], source: str = "api") -> dict[str, Any]:
        return self._post("/predict/batch", {"records": records, "source": source})

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        return self._post("/predict?source=try", record)

    def labels(self, first_log_id: int, labels: list[int]) -> dict[str, Any]:
        return self._post("/labels", {"first_log_id": first_log_id, "labels": labels})

    def get(self, path: str) -> dict[str, Any]:
        r = httpx.get(f"{self.base_url}{path}", timeout=self.timeout)
        r.raise_for_status()
        return r.json()
