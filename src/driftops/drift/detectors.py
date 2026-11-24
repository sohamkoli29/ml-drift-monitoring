"""The three drift detectors behind one interface.

``detector.score(reference, current) -> {feature: FeatureScore}``

* PSI: sum over bins of (q - p) * ln(q / p), p = reference share, q = current share,
  both clipped at 1e-4. Numeric and categorical. Flag at PSI >= 0.10.
  (PSI equals KL(q||p) + KL(p||q), the symmetric KL divergence.)
* KS: two-sample Kolmogorov-Smirnov statistic D (scipy ks_2samp). Numeric only.
  Flag when p < alpha (alpha calibrated on no-drift windows).
* Wasserstein: earth mover's distance divided by the reference standard deviation.
  Numeric only. Flag above a per-feature threshold (calibrated on no-drift windows).

Each detector precomputes what it needs from the reference once and caches it, keyed by
the reference frame's identity, so scoring many windows against one reference is cheap.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from driftops.config import CONFIG_DIR, feature_lists, params
from driftops.drift.binning import categorical_bins, numeric_bins

THRESHOLDS_PATH = CONFIG_DIR / "thresholds.json"


@dataclass
class FeatureScore:
    score: float
    flagged: bool
    p_value: float | None = None
    threshold: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def psi_value(p: np.ndarray, q: np.ndarray, clip: float = 1e-4) -> tuple[float, np.ndarray]:
    """Return (PSI, per-bin terms) for reference shares p and current shares q."""
    p = np.clip(np.asarray(p, dtype=float), clip, None)
    q = np.clip(np.asarray(q, dtype=float), clip, None)
    terms = (q - p) * np.log(q / p)
    return float(terms.sum()), terms


def _numeric(values: pd.Series) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[~np.isnan(arr)]


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


class _Cached:
    def __init__(self) -> None:
        self._key: tuple[int, int] | None = None
        self._prep: dict[str, Any] = {}

    def prepared(self, reference: pd.DataFrame) -> dict[str, Any]:
        key = (id(reference), len(reference))
        if key != self._key:
            self._prep = self.prepare(reference)
            self._key = key
        return self._prep

    def prepare(self, reference: pd.DataFrame) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


class PSIDetector(_Cached):
    name = "psi"
    numeric_only = False

    def __init__(self, bins: int | None = None, flag: float | None = None) -> None:
        super().__init__()
        cfg = params()["detectors"]["psi"]
        self.n_bins = bins or cfg["bins"]
        self.flag = flag if flag is not None else cfg["flag"]
        self.clip = cfg["clip"]

    def features(self) -> list[str]:
        numeric, categorical = feature_lists()
        return numeric + categorical

    def prepare(self, reference: pd.DataFrame) -> dict[str, Any]:
        numeric, categorical = feature_lists()
        prep = {}
        for col in numeric:
            b = numeric_bins(reference[col], self.n_bins)
            prep[col] = (b, b.shares(reference[col]))
        for col in categorical:
            b = categorical_bins(reference[col])
            prep[col] = (b, b.shares(reference[col]))
        return prep

    def details(self, reference: pd.DataFrame, current: pd.DataFrame, col: str) -> dict:
        bins, p = self.prepared(reference)[col]
        q = bins.shares(current[col])
        value, terms = psi_value(p, q, self.clip)
        labels = bins.labels() if hasattr(bins, "edges") else bins.labels_all
        return {"value": value, "p": p, "q": q, "terms": terms, "labels": labels, "bins": bins}

    def score(self, reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, FeatureScore]:
        out = {}
        for col in self.features():
            value = self.details(reference, current, col)["value"]
            out[col] = FeatureScore(value, value >= self.flag, None, self.flag)
        return out


class KSDetector(_Cached):
    name = "ks"
    numeric_only = True

    def __init__(self, alpha: float | None = None) -> None:
        super().__init__()
        if alpha is None:
            alpha = load_thresholds().get("ks_alpha", params()["detectors"]["ks"]["alpha"])
        self.alpha = float(alpha)

    def features(self) -> list[str]:
        return feature_lists()[0]

    def prepare(self, reference: pd.DataFrame) -> dict[str, Any]:
        return {col: np.sort(_numeric(reference[col])) for col in self.features()}

    def score(self, reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, FeatureScore]:
        prep = self.prepared(reference)
        out = {}
        for col in self.features():
            cur = _numeric(current[col])
            if len(cur) == 0:
                out[col] = FeatureScore(0.0, False, 1.0, self.alpha)
                continue
            res = ks_2samp(prep[col], cur)
            p = float(res.pvalue)
            out[col] = FeatureScore(float(res.statistic), p < self.alpha, p, self.alpha)
        return out


class WassersteinDetector(_Cached):
    name = "wasserstein"
    numeric_only = True

    def __init__(self, thresholds: dict[str, float] | None = None) -> None:
        super().__init__()
        if thresholds is None:
            thresholds = load_thresholds().get("wasserstein", {})
        self.default = params()["detectors"]["wasserstein"]["default_threshold"]
        self.thresholds = {c: float(thresholds.get(c, self.default)) for c in self.features()}

    def features(self) -> list[str]:
        return feature_lists()[0]

    def prepare(self, reference: pd.DataFrame) -> dict[str, Any]:
        prep = {}
        for col in self.features():
            ref = _numeric(reference[col])
            std = float(ref.std()) or 1.0
            prep[col] = (ref, std)
        return prep

    def score(self, reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, FeatureScore]:
        prep = self.prepared(reference)
        out = {}
        for col in self.features():
            ref, std = prep[col]
            cur = _numeric(current[col])
            value = float(wasserstein_distance(ref, cur) / std) if len(cur) else 0.0
            thr = self.thresholds[col]
            out[col] = FeatureScore(value, value > thr, None, thr)
        return out


def default_detectors() -> list[PSIDetector | KSDetector | WassersteinDetector]:
    return [PSIDetector(), KSDetector(), WassersteinDetector()]
