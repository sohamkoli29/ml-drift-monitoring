"""Turn detector scores for one window into severity, agreement and a plain-language
explanation.

Per-detector severity (share = flagged features / features the detector can see):
  high   if share >= 0.40, or (PSI only) max PSI > 0.25
  none   if share < 0.15 and max PSI < 0.10 (the PSI condition only applies to PSI)
  medium otherwise
Window severity is the PSI severity. A detector "agrees" when its severity is medium or
high. A detector is "applicable" when it can see at least one feature that any detector
flagged; KS and Wasserstein cannot see categorical features.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from driftops.config import feature_lists, params
from driftops.drift.binning import MISSING, OTHER
from driftops.drift.detectors import FeatureScore

LEVELS = ("none", "medium", "high")


def level_rank(level: str) -> int:
    return LEVELS.index(level)


def detector_severity(name: str, scores: dict[str, FeatureScore]) -> dict[str, Any]:
    cfg = params()["detectors"]
    n = len(scores)
    flagged = sorted(f for f, s in scores.items() if s.flagged)
    share = len(flagged) / n if n else 0.0
    max_score = max((s.score for s in scores.values()), default=0.0)
    is_psi = name == "psi"
    if share >= cfg["severity"]["high_share"] or (is_psi and max_score > cfg["psi"]["high"]):
        level = "high"
    elif share < cfg["severity"]["none_share"] and (not is_psi or max_score < cfg["psi"]["flag"]):
        level = "none"
    else:
        level = "medium"
    return {
        "level": level,
        "share": round(share, 4),
        "flagged": flagged,
        "n_features": n,
        "max_score": float(max_score),
        "scores": {f: s.as_dict() for f, s in scores.items()},
    }


def describe_change(feature: str, reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """One sentence a non-expert can read, plus the numbers behind it."""
    numeric, _ = feature_lists()
    name = feature.replace("_", " ")
    if feature in numeric:
        ref = reference[feature].astype(float)
        cur = current[feature].astype(float)
        ref_std = float(ref.std(ddof=0)) or 1.0
        shift = (float(cur.mean()) - float(ref.mean())) / ref_std
        spread = float(cur.std(ddof=0)) / ref_std
        if abs(shift) >= 0.1 or not 0.8 <= spread <= 1.25:
            verb = "rose" if shift > 0 else "fell"
            text = (
                f"Average {name} {verb} from {ref.mean():.1f} to {cur.mean():.1f} "
                f"({shift:+.2f} reference std)"
            )
            if not 0.8 <= spread <= 1.25:
                text += f"; spread is {spread:.1f}x the reference"
        else:
            text = f"The shape of {name} changed while its average stayed near {ref.mean():.1f}"
        return {
            "kind": "numeric",
            "text": text,
            "mean_shift_std": round(shift, 3),
            "spread_ratio": round(spread, 3),
        }

    def shares(s: pd.Series) -> pd.Series:
        clean = s.astype(object).where(s.notna(), MISSING).astype(str)
        return clean.value_counts(normalize=True)

    ref_s, cur_s = shares(reference[feature]), shares(current[feature])
    known = set(ref_s.index)
    unseen = float(cur_s[[c for c in cur_s.index if c not in known]].sum())
    cats = sorted(known | set(cur_s.index))
    deltas = {c: float(cur_s.get(c, 0.0) - ref_s.get(c, 0.0)) for c in cats}
    if unseen >= 0.02:
        text = f"Values of {name} never seen in training now make up {unseen:.1%} of rows"
        top = OTHER
    else:
        top = max(deltas, key=lambda c: abs(deltas[c]))
        label = "missing values" if top == MISSING else f"'{top}'"
        text = (
            f"Share of {label} in {name} went from {ref_s.get(top, 0.0):.1%} "
            f"to {cur_s.get(top, 0.0):.1%}"
        )
    return {
        "kind": "categorical",
        "text": text,
        "category": top,
        "share_delta": round(deltas.get(top, unseen), 4),
    }


def analyse_window(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    detectors: list,
    top_k: int = 3,
) -> dict[str, Any]:
    results = {d.name: detector_severity(d.name, d.score(reference, current)) for d in detectors}
    coverage = {d.name: set(d.features()) for d in detectors}
    flagged_any = sorted({f for r in results.values() for f in r["flagged"]})
    applicable = [n for n, feats in coverage.items() if feats & set(flagged_any)]
    agreeing = [n for n, r in results.items() if r["level"] != "none"]
    psi_scores = results.get("psi", {}).get("scores", {})
    ranked = sorted(psi_scores, key=lambda f: psi_scores[f]["score"], reverse=True)
    top = []
    for feat in ranked[:top_k]:
        entry = {"feature": feat, "psi": round(psi_scores[feat]["score"], 4)}
        entry.update(describe_change(feat, reference, current))
        top.append(entry)
    return {
        "rows": len(current),
        "severity": results.get("psi", {}).get("level", "none"),
        "detectors": results,
        "flagged_features": flagged_any,
        "agreeing": agreeing,
        "applicable": applicable,
        "n_agreeing": len(agreeing),
        "n_applicable": len(applicable),
        "top_features": top,
    }


def explanation_scores(top: list[str], truth: list[str], k: int = 3) -> dict[str, float | None]:
    """precision@k and recall@k of the ranked features against the injected ones."""
    if not truth:
        return {"precision_at_k": None, "recall_at_k": None}
    hits = len(set(top[:k]) & set(truth))
    return {
        "precision_at_k": hits / min(k, len(top)) if top else 0.0,
        "recall_at_k": hits / len(truth),
    }


def mean_or_none(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None
