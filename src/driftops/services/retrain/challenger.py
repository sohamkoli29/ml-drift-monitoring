"""Train a challenger and judge it against the champion.

Training data: labelled rows collected since drift began (minus a validation slice),
plus a sample of the original training data. Recent rows get a higher weight so the
model leans towards the new situation without forgetting the old one.

  standard recipe: 5,000 reference rows, recent rows weighted 5x
  strong recipe:   2,000 reference rows, recent rows weighted 15x

Validation: the last 20% of the post-drift labelled rows, never trained on, scored by
both models. Promote only if challenger F1 >= champion F1 + 0.01 and its per-row latency
is at most 1.5x the champion's. With about 1,000 validation rows, F1 itself moves by
roughly +-0.03 from sampling alone, which is why a promoted model is checked again live.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from driftops.config import all_features, params
from driftops.model.pipeline import build_pipeline

ALGORITHMS = {
    "LogisticRegression": "logistic_regression",
    "RandomForestClassifier": "random_forest",
    "GradientBoostingClassifier": "gradient_boosting",
}


@dataclass
class Validation:
    champion_f1: float
    challenger_f1: float
    gain: float
    champion_ms_per_row: float
    challenger_ms_per_row: float
    latency_ratio: float
    rows: int
    promote: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def recipe(name: str | None = None) -> dict[str, Any]:
    cfg = params()["retrain"]
    name = name or cfg["default_recipe"]
    if name not in cfg["recipes"]:
        raise ValueError(f"Unknown recipe '{name}'. Choose one of {', '.join(cfg['recipes'])}.")
    return {"name": name, **cfg["recipes"][name]}


def split_recent(labeled: pd.DataFrame, fraction: float | None = None):
    """Chronological split: the newest ``fraction`` of rows is held out for validation."""
    fraction = params()["retrain"]["validation_fraction"] if fraction is None else fraction
    labeled = labeled.sort_values("id") if "id" in labeled else labeled
    cut = int(round(len(labeled) * (1 - fraction)))
    return labeled.iloc[:cut], labeled.iloc[cut:]


def training_set(
    recent: pd.DataFrame, base: pd.DataFrame, rec: dict[str, Any], seed: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n_ref = min(int(rec["reference_rows"]), len(base))
    sample = base.sample(n=n_ref, random_state=seed) if n_ref else base.iloc[:0]
    x = pd.concat([recent[all_features()], sample[all_features()]], ignore_index=True)
    y = np.concatenate(
        [recent["label"].astype(int).to_numpy(), sample["income"].astype(int).to_numpy()]
    )
    w = np.concatenate([np.full(len(recent), float(rec["recent_weight"])), np.ones(n_ref)])
    return x, y, w


def train(
    recent: pd.DataFrame,
    base: pd.DataFrame,
    algorithm: str,
    rec: dict[str, Any] | None = None,
    seed: int = 42,
):
    rec = rec or recipe()
    x, y, w = training_set(recent, base, rec, seed)
    pipe = build_pipeline(algorithm, seed)
    pipe.fit(x, y, clf__sample_weight=w)
    return pipe, {"recent_rows": len(recent), "reference_rows": len(x) - len(recent)}


def ms_per_row(model, x: pd.DataFrame, repeats: int = 3) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(x)
        times.append((time.perf_counter() - start) * 1000 / max(len(x), 1))
    return float(np.median(times))


def f1_on(model, frame: pd.DataFrame) -> float:
    pred = (model.predict_proba(frame[all_features()])[:, 1] >= 0.5).astype(int)
    return float(f1_score(frame["label"].astype(int), pred, zero_division=0))


def validate(champion, challenger, validation: pd.DataFrame) -> Validation:
    cfg = params()["retrain"]
    champ_f1 = f1_on(champion, validation)
    chall_f1 = f1_on(challenger, validation)
    x = validation[all_features()]
    champ_ms, chall_ms = ms_per_row(champion, x), ms_per_row(challenger, x)
    ratio = chall_ms / champ_ms if champ_ms > 0 else 1.0
    gain = chall_f1 - champ_f1
    if gain < cfg["min_f1_gain"]:
        ok = False
        reason = (
            f"Challenger rejected: F1 gain {gain:+.3f} is below the required "
            f"+{cfg['min_f1_gain']:.2f}."
        )
    elif ratio > cfg["max_latency_ratio"]:
        ok = False
        reason = f"Challenger rejected: it is {ratio:.1f}x slower than the champion."
    else:
        ok = True
        reason = f"Challenger accepted: F1 {chall_f1:.3f} vs {champ_f1:.3f} ({gain:+.3f})."
    return Validation(
        round(champ_f1, 5),
        round(chall_f1, 5),
        round(gain, 5),
        round(champ_ms, 5),
        round(chall_ms, 5),
        round(ratio, 3),
        len(validation),
        ok,
        reason,
    )
