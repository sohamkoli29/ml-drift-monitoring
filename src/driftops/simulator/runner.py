"""Generate a scenario's windows with ground truth.

Windows are 1,000-row slices of the shuffled production pool. The pool holds about 19
windows; longer scenarios reshuffle it (seed + 1000 * pass), so later windows repeat
rows from earlier ones.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from driftops.simulator.effects import (
    apply_effects,
    apply_label_effects,
    reference_stats,
    scale_effects,
    scale_label_effects,
)
from driftops.simulator.scenarios import Scenario
from driftops.simulator.stream import shuffled_windows


@dataclass
class Truth:
    window: int
    drift_active: bool
    intensity: float
    shifted_features: list[str] = field(default_factory=list)
    label_changes: int = 0

    def as_dict(self) -> dict:
        return {
            "window": self.window,
            "drift_active": self.drift_active,
            "intensity": round(self.intensity, 4),
            "shifted_features": self.shifted_features,
            "label_changes": self.label_changes,
        }


def raw_windows(pool: pd.DataFrame, seed: int, size: int, count: int) -> Iterator[pd.DataFrame]:
    made, rnd = 0, 0
    while made < count:
        for w in shuffled_windows(pool, seed + 1000 * rnd, size):
            yield w
            made += 1
            if made >= count:
                return
        rnd += 1


def generate(
    scenario: Scenario,
    reference: pd.DataFrame,
    pool: pd.DataFrame,
    seed: int,
    size: int = 1000,
    windows: int | None = None,
) -> Iterator[tuple[pd.DataFrame, Truth]]:
    stats = reference_stats(reference)
    effects = scale_effects(scenario.effects, scenario.strength)
    label_effects = scale_label_effects(scenario.label_effects, scenario.strength)
    count = windows or scenario.windows
    for i, raw in enumerate(raw_windows(pool, seed, size, count)):
        rng = np.random.default_rng([seed, i])
        a = scenario.intensity(i)
        window = apply_effects(raw, effects, a, stats, rng)
        window, changed = apply_label_effects(window, label_effects, a, rng)
        truth = Truth(i, a > 0, a, scenario.shifted_features if a > 0 else [], changed)
        yield window, truth
