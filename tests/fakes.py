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
