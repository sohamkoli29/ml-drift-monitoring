"""Fake model and registry so service tests never touch MLflow."""

from __future__ import annotations

import numpy as np


class FakeModel:
    """Probability rises with age; ignores everything else."""

    def __init__(self, shift: float = 0.0, fail: bool = False) -> None:
        self.shift = shift
        self.fail = fail

    def predict_proba(self, x):
        if self.fail:
            raise ValueError("boom")
        age = x["age"].fillna(40).to_numpy(dtype=float)
        p = np.clip((age - 20) / 60 + self.shift, 0, 1)
        return np.column_stack([1 - p, p])


class FakeRegistry:
    def __init__(self, models: dict[str, object] | None = None, aliases=None) -> None:
        self.models = models if models is not None else {"1": FakeModel()}
        self.aliases = dict(aliases if aliases is not None else {"champion": "1"})
        self.loaded: list[str] = []

    def resolve(self, alias):
        return self.aliases.get(alias)

    def set_alias(self, alias, version):
        assert isinstance(version, str)
        self.aliases[alias] = version

    def delete_alias(self, alias):
        self.aliases.pop(alias, None)

    def load(self, version):
        self.loaded.append(version)
        return self.models[version]

    def versions(self):
        return []


class MemoryRegistry(FakeRegistry):
    """In-memory registry that also accepts new versions, like MLflow."""

    def __init__(self, first_model) -> None:
        super().__init__({"1": first_model}, {"champion": "1"})
        self.tags: dict[str, dict] = {"1": {"role": "initial"}}

    def register(self, model, x_sample, run_params, metrics, profile, tags) -> str:
        version = str(len(self.models) + 1)
        self.models[version] = model
        self.tags[version] = dict(tags)
        return version


class TestClientApi:
    """InferenceClient look-alike that calls an in-process FastAPI TestClient."""

    __test__ = False

    def __init__(self, client) -> None:
        self.client = client

    def reload(self):
        return self.client.post("/reload").json()

    def predict_batch(self, records, source="api"):
        r = self.client.post("/predict/batch", json={"records": records, "source": source})
        r.raise_for_status()
        return r.json()

    def labels(self, first_log_id, labels):
        return self.client.post(
            "/labels", json={"first_log_id": first_log_id, "labels": labels}
        ).json()

    def predict_one(self, record):
        r = self.client.post("/predict?source=try", json=record)
        r.raise_for_status()
        return r.json()

    def get(self, path):
        r = self.client.get(path)
        r.raise_for_status()
        return r.json()
