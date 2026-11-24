"""Drift scenarios loaded from config/scenarios/*.yaml.

A scenario says when drift starts (``onset``, a window index), how it grows (``kind``:
none, sudden, gradual, sudden_concept), what changes (``effects`` on features and
``label_effects`` on the ground truth) and how strongly (``strength`` scales every
effect, so one file can be replayed weaker or stronger).

Detectors only see the features. A label change on its own is invisible to them, which is
why ``sudden_concept`` pairs a covariate shift with a label change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from driftops.config import CONFIG_DIR, all_features

SCENARIO_DIR = CONFIG_DIR / "scenarios"
KINDS = ("none", "sudden", "gradual", "sudden_concept")
EFFECTS = ("shift_std", "scale_std", "swap_category")
LABEL_EFFECTS = ("set_label",)
OPS = ("eq", "ne", "gt", "ge", "lt", "le", "in")


class ScenarioError(ValueError):
    pass


@dataclass
class Scenario:
    name: str
    kind: str
    description: str = ""
    windows: int = 24
    onset: int = 6
    ramp: int = 8
    strength: float = 1.0
    effects: list[dict[str, Any]] = field(default_factory=list)
    label_effects: list[dict[str, Any]] = field(default_factory=list)

    def intensity(self, window: int) -> float:
        """0 before onset; 1 after a sudden onset; a linear ramp for gradual drift."""
        if self.kind == "none" or window < self.onset:
            return 0.0
        if self.kind == "gradual":
            return min(1.0, (window - self.onset + 1) / max(self.ramp, 1))
        return 1.0

    @property
    def shifted_features(self) -> list[str]:
        return sorted({e["feature"] for e in self.effects})

    @property
    def changes_labels(self) -> bool:
        return bool(self.label_effects)


def _check_condition(cond: dict[str, Any], where: str) -> None:
    if cond.get("feature") not in all_features():
        raise ScenarioError(f"{where}: unknown feature '{cond.get('feature')}'.")
    if cond.get("op") not in OPS:
        raise ScenarioError(f"{where}: op must be one of {', '.join(OPS)}.")


def validate(raw: dict[str, Any], source: str = "scenario") -> Scenario:
    if not isinstance(raw, dict):
        raise ScenarioError(f"{source}: expected a mapping at the top level.")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ScenarioError(f"{source}: kind must be one of {', '.join(KINDS)}, got {kind!r}.")
    sc = Scenario(
        name=str(raw.get("name", Path(source).stem)),
        kind=kind,
        description=str(raw.get("description", "")),
        windows=int(raw.get("windows", 24)),
        onset=int(raw.get("onset", 6)),
        ramp=int(raw.get("ramp", 8)),
        strength=float(raw.get("strength", 1.0)),
        effects=list(raw.get("effects") or []),
        label_effects=list(raw.get("label_effects") or []),
    )
    if sc.windows < 1 or not 0 <= sc.onset <= sc.windows:
        raise ScenarioError(f"{source}: need windows >= 1 and 0 <= onset <= windows.")
    for i, eff in enumerate(sc.effects):
        where = f"{source} effect {i + 1}"
        if eff.get("type") not in EFFECTS:
            raise ScenarioError(f"{where}: type must be one of {', '.join(EFFECTS)}.")
        if eff.get("feature") not in all_features():
            raise ScenarioError(f"{where}: unknown feature '{eff.get('feature')}'.")
        if eff["type"] == "swap_category" and not {"from", "to"} <= set(eff):
            raise ScenarioError(f"{where}: swap_category needs 'from' and 'to'.")
        if eff["type"] != "swap_category" and "amount" not in eff:
            raise ScenarioError(f"{where}: {eff['type']} needs 'amount'.")
    for i, eff in enumerate(sc.label_effects):
        where = f"{source} label effect {i + 1}"
        if eff.get("type") not in LABEL_EFFECTS:
            raise ScenarioError(f"{where}: type must be one of {', '.join(LABEL_EFFECTS)}.")
        if eff.get("value") not in (0, 1) or not 0 <= float(eff.get("rate", -1)) <= 1:
            raise ScenarioError(f"{where}: needs value 0 or 1 and a rate between 0 and 1.")
        for cond in eff.get("when", []):
            _check_condition(cond, where)
    if sc.kind == "none" and (sc.effects or sc.label_effects):
        raise ScenarioError(f"{source}: kind 'none' must not have effects.")
    if sc.kind == "sudden_concept" and not sc.label_effects:
        raise ScenarioError(f"{source}: sudden_concept needs label_effects.")
    return sc


def load(name_or_path: str | Path, strength: float | None = None) -> Scenario:
    path = Path(name_or_path)
    if not path.suffix:
        path = SCENARIO_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        names = ", ".join(available())
        raise ScenarioError(f"No scenario '{name_or_path}'. Available: {names}.")
    sc = validate(yaml.safe_load(path.read_text(encoding="utf-8")), path.name)
    if strength is not None:
        sc.strength = float(strength)
    return sc


def available() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))
