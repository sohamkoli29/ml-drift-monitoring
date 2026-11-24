"""Small per-feature payloads that drive the animated explainers in the app.

For each analysed window and feature this records what the animation needs, from the
same numbers the detectors used:

* psi: bin labels, reference and current shares, per-bin (q - p) ln(q / p) terms, total
* ks: reference and current empirical CDFs on a shared grid (about 100 points), the
  location of the largest gap D, the p-value and alpha
* wasserstein: reference and current histograms on shared bins, the cumulative
  difference profile |F_cur - F_ref| whose area is the distance, quantile pairs showing
  where each slice of "earth" moves, and the normalised cost against the threshold

KS and Wasserstein payloads are ``None`` for categorical features, with a reason.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from driftops.config import feature_lists

GRID_POINTS = 100
HIST_BINS = 30
QUANTILE_PAIRS = 20


def _r(values, digits: int = 5) -> list[float]:
    return [round(float(v), digits) for v in values]


def _clean(values: pd.Series) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[~np.isnan(arr)]


def _ecdf(sorted_values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.searchsorted(sorted_values, grid, side="right") / max(len(sorted_values), 1)


def psi_payload(psi_detector, reference: pd.DataFrame, current: pd.DataFrame, feature: str):
    d = psi_detector.details(reference, current, feature)
    edges = getattr(d["bins"], "edges", None)
    return {
        "labels": d["labels"],
        "edges": _r(edges) if edges is not None else None,
        "reference": _r(d["p"]),
        "current": _r(d["q"]),
        "terms": _r(d["terms"], 6),
        "value": round(d["value"], 6),
        "flag": psi_detector.flag,
        "levels": {"medium": 0.10, "high": 0.25},
    }


def ks_payload(reference: np.ndarray, current: np.ndarray, alpha: float) -> dict[str, Any]:
    ref, cur = np.sort(reference), np.sort(current)
    pooled = np.concatenate([ref, cur])
    # Evaluate at every distinct value so the reported D is exact, then thin for drawing.
    support = np.unique(pooled)
    f_ref, f_cur = _ecdf(ref, support), _ecdf(cur, support)
    gaps = np.abs(f_cur - f_ref)
    i = int(np.argmax(gaps))
    res = ks_2samp(ref, cur)
    if len(support) > GRID_POINTS:
        keep = np.unique(np.linspace(0, len(support) - 1, GRID_POINTS).round().astype(int))
        keep = np.unique(np.append(keep, i))
    else:
        keep = np.arange(len(support))
    return {
        "x": _r(support[keep]),
        "reference_cdf": _r(f_ref[keep], 4),
        "current_cdf": _r(f_cur[keep], 4),
        "d": round(float(res.statistic), 5),
        "x_at_d": round(float(support[i]), 5),
        "reference_at_d": round(float(f_ref[i]), 4),
        "current_at_d": round(float(f_cur[i]), 4),
        "p_value": float(res.pvalue),
        "alpha": alpha,
        "flagged": bool(res.pvalue < alpha),
    }


def wasserstein_payload(
    reference: np.ndarray, current: np.ndarray, threshold: float
) -> dict[str, Any]:
    ref, cur = np.sort(reference), np.sort(current)
    std = float(ref.std()) or 1.0
    lo = float(min(np.quantile(ref, 0.001), np.quantile(cur, 0.001)))
    hi = float(max(np.quantile(ref, 0.999), np.quantile(cur, 0.999)))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, HIST_BINS + 1)
    h_ref, _ = np.histogram(np.clip(ref, lo, hi), bins=edges)
    h_cur, _ = np.histogram(np.clip(cur, lo, hi), bins=edges)
    grid = np.linspace(lo, hi, GRID_POINTS)
    diff = _ecdf(cur, grid) - _ecdf(ref, grid)
    qs = (np.arange(QUANTILE_PAIRS) + 0.5) / QUANTILE_PAIRS
    raw = float(wasserstein_distance(ref, cur))
    value = raw / std
    return {
        "edges": _r(edges),
        "reference_hist": _r(h_ref / max(len(ref), 1), 5),
        "current_hist": _r(h_cur / max(len(cur), 1), 5),
        "grid": _r(grid),
        "cdf_difference": _r(diff, 4),
        "moves": [
            {"q": round(float(q), 3), "from": round(float(a), 4), "to": round(float(b), 4)}
            for q, a, b in zip(qs, np.quantile(cur, qs), np.quantile(ref, qs), strict=True)
        ],
        "distance": round(raw, 5),
        "reference_std": round(std, 5),
        "value": round(value, 5),
        "threshold": threshold,
        "flagged": bool(value > threshold),
    }


def feature_payload(
    feature: str, reference: pd.DataFrame, current: pd.DataFrame, detectors: list
) -> dict[str, Any]:
    by_name = {d.name: d for d in detectors}
    numeric, _ = feature_lists()
    out: dict[str, Any] = {
        "feature": feature,
        "kind": "numeric" if feature in numeric else "categorical",
        "psi": psi_payload(by_name["psi"], reference, current, feature),
    }
    if feature in numeric:
        ref, cur = _clean(reference[feature]), _clean(current[feature])
        out["ks"] = ks_payload(ref, cur, by_name["ks"].alpha)
        out["wasserstein"] = wasserstein_payload(
            ref, cur, by_name["wasserstein"].thresholds[feature]
        )
    else:
        reason = (
            "KS and Wasserstein need numbers; this feature is categorical, so only PSI sees it."
        )
        out["ks"] = None
        out["wasserstein"] = None
        out["not_applicable_reason"] = reason
    return out


def window_payloads(reference: pd.DataFrame, current: pd.DataFrame, detectors: list) -> dict:
    numeric, categorical = feature_lists()
    return {f: feature_payload(f, reference, current, detectors) for f in numeric + categorical}
