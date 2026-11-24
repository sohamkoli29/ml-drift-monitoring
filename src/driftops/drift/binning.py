"""Reference binning shared by the reference profile and the PSI detector.

Numeric features use quantile bins from the reference (10 by default). Only unique inner
edges are kept, so zero-heavy features such as capital_gain collapse to 2 bins
(``<= 0`` and ``> 0``). That is expected, not a bug.

Categorical features use the reference categories, missing values as their own
``__MISSING__`` category, and an ``__OTHER__`` bin for values never seen in the reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "__MISSING__"
OTHER = "__OTHER__"


@dataclass
class NumericBins:
    edges: list[float]  # inner edges; bin i holds values in (edges[i-1], edges[i]]

    @property
    def n_bins(self) -> int:
        return len(self.edges) + 1

    def assign(self, values: pd.Series | np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        return np.searchsorted(np.asarray(self.edges), arr, side="left")

    def shares(self, values: pd.Series | np.ndarray) -> np.ndarray:
        idx = self.assign(values)
        counts = np.bincount(idx, minlength=self.n_bins).astype(float)
        total = counts.sum()
        return counts / total if total else counts

    def labels(self) -> list[str]:
        edges = self.edges
        if not edges:
            return ["all"]
        out = [f"<= {edges[0]:g}"]
        out += [f"{lo:g} to {hi:g}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
        out.append(f"> {edges[-1]:g}")
        return out


@dataclass
class CategoricalBins:
    categories: list[str] = field(default_factory=list)  # excludes OTHER

    @property
    def labels_all(self) -> list[str]:
        return [*self.categories, OTHER]

    def shares(self, values: pd.Series) -> np.ndarray:
        clean = pd.Series(values, dtype=object).where(pd.Series(values).notna(), MISSING)
        clean = clean.astype(str)
        known = set(self.categories)
        clean = clean.where(clean.isin(known), OTHER)
        counts = clean.value_counts()
        arr = np.array([counts.get(c, 0) for c in self.labels_all], dtype=float)
        total = arr.sum()
        return arr / total if total else arr


def numeric_bins(reference: pd.Series, n_bins: int = 10) -> NumericBins:
    arr = np.asarray(reference, dtype=float)
    arr = arr[~np.isnan(arr)]
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    inner = np.unique(np.quantile(arr, qs))
    # An edge equal to the maximum would leave the last bin empty in the reference.
    inner = inner[inner < arr.max()]
    return NumericBins(edges=[float(e) for e in inner])


def categorical_bins(reference: pd.Series) -> CategoricalBins:
    clean = pd.Series(reference, dtype=object)
    clean = clean.where(clean.notna(), MISSING).astype(str)
    cats = sorted(clean.unique().tolist())
    return CategoricalBins(categories=cats)
