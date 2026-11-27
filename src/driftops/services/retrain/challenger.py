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


def ms_per_row(model, x: pd.DataFrame, repeats: int = 7) -> float:
    """Scoring time per row: warm up once, then take the fastest of several runs. The
    minimum is the least disturbed by other processes on a busy machine."""
    model.predict_proba(x.head(50))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(x)
        times.append((time.perf_counter() - start) * 1000 / max(len(x), 1))
    return float(np.min(times))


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
    elif ratio > cfg["max_latency_ratio"] and chall_ms - champ_ms > cfg["min_latency_gap_ms"]:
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


# ---- data for the "How drift is fixed" page ---------------------------------------------
def _confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    return {
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
    }


def _segments(feature: str, base: pd.DataFrame, recent: pd.DataFrame) -> tuple[list[str], Any]:
    """Segment labels and a function mapping a frame to segment labels."""
    from driftops.config import feature_lists

    numeric, _ = feature_lists()
    if feature in numeric:
        values = base[feature].astype(float).dropna()
        edges = np.unique(np.quantile(values, [0.25, 0.5, 0.75]))
        edges = edges[edges < values.max()]
        labels = (
            [f"<= {edges[0]:g}"]
            + [f"{a:g} to {b:g}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
            + [f"> {edges[-1]:g}"]
            if len(edges)
            else ["all"]
        )

        def assign(frame: pd.DataFrame) -> pd.Series:
            idx = np.searchsorted(edges, frame[feature].astype(float).to_numpy(), side="left")
            return pd.Series([labels[i] for i in idx], index=frame.index)

        return labels, assign
    both = pd.concat([base[feature], recent[feature]]).astype(object).fillna("missing")
    top = both.value_counts().head(5).index.tolist()
    labels = [str(t) for t in top] + ["other"]

    def assign(frame: pd.DataFrame) -> pd.Series:
        s = frame[feature].astype(object).fillna("missing").astype(str)
        return s.where(s.isin(labels[:-1]), "other")

    return labels, assign


def attempt_details(
    champion,
    challenger,
    validation: pd.DataFrame,
    recent: pd.DataFrame,
    base: pd.DataFrame,
    rec: dict[str, Any],
    features: list[str],
) -> dict[str, Any]:
    """What the retraining page shows: the training mix, both models' confusion matrices on
    the validation rows, and per-segment label rates and error rates."""
    y = validation["label"].astype(int).to_numpy()
    x = validation[all_features()]
    old = (champion.predict_proba(x)[:, 1] >= 0.5).astype(int)
    new = (challenger.predict_proba(x)[:, 1] >= 0.5).astype(int)
    n_ref = min(int(rec["reference_rows"]), len(base))
    weight = float(rec["recent_weight"])
    features = list(features[:2])
    outcome = outcome_feature(base, recent, exclude=features)
    if outcome:
        features.append(outcome)
    segments = []
    for feature in features:
        labels, assign = _segments(feature, base, recent)
        seg_base, seg_recent, seg_val = assign(base), assign(recent), assign(validation)
        rows = []
        for label in labels:
            b = base[seg_base == label]
            r = recent[seg_recent == label]
            mask = (seg_val == label).to_numpy()
            n_val = int(mask.sum())
            rows.append(
                {
                    "segment": label,
                    "reference_share": round(len(b) / max(len(base), 1), 4),
                    "recent_share": round(len(r) / max(len(recent), 1), 4),
                    "reference_positive_rate": round(float(b["income"].mean()), 4)
                    if len(b)
                    else None,
                    "recent_positive_rate": round(float(r["label"].mean()), 4) if len(r) else None,
                    "validation_rows": n_val,
                    "old_error": round(float((old[mask] != y[mask]).mean()), 4) if n_val else None,
                    "new_error": round(float((new[mask] != y[mask]).mean()), 4) if n_val else None,
                }
            )
        why = "outcome" if feature == outcome else "inputs"
        segments.append({"feature": feature, "why": why, "segments": rows})
    return {
        "mix": {
            "recent_rows": len(recent),
            "reference_rows": n_ref,
            "validation_rows": len(validation),
            "recent_weight": weight,
            "recent_weight_share": round(len(recent) * weight / (len(recent) * weight + n_ref), 4),
            "recent_ids": [int(recent["id"].min()), int(recent["id"].max())]
            if len(recent)
            else None,
            "validation_ids": (
                [int(validation["id"].min()), int(validation["id"].max())]
                if len(validation)
                else None
            ),
            "reference_positive_rate": round(float(base["income"].mean()), 4),
            "recent_positive_rate": round(float(recent["label"].mean()), 4)
            if len(recent)
            else None,
        },
        "confusion": {"champion": _confusion(y, old), "challenger": _confusion(y, new)},
        "segments": segments,
    }


def outcome_feature(base: pd.DataFrame, recent: pd.DataFrame, exclude: list[str]) -> str | None:
    """The feature with the group whose share earning over 50K moved most (groups holding at
    least 5% of recent rows). This finds label changes the drift detectors cannot see."""
    best, best_gap = None, 0.0
    for feature in all_features():
        if feature in exclude:
            continue
        _, assign = _segments(feature, base, recent)
        seg_base, seg_recent = assign(base), assign(recent)
        for label in seg_recent.unique():
            r = recent[seg_recent == label]
            b = base[seg_base == label]
            if len(r) < 0.05 * len(recent) or len(b) < 50:
                continue
            gap = abs(float(r["label"].mean()) - float(b["income"].mean()))
            if gap > best_gap:
                best, best_gap = feature, gap
    return best
