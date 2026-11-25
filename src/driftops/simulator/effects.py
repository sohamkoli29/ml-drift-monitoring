"""Apply a scenario's feature and label effects to one window at a given intensity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from driftops.config import params

INTEGER_FEATURES = {"age", "education_num", "hours_per_week", "capital_gain", "capital_loss"}
NON_NEGATIVE = {"capital_gain", "capital_loss"}
LIMITS = {"age": (17, 90), "education_num": (1, 16), "hours_per_week": (1, 99)}


def reference_stats(reference: pd.DataFrame) -> dict[str, tuple[float, float]]:
    return {
        c: (float(reference[c].mean()), float(reference[c].std(ddof=0)) or 1.0)
        for c in params()["data"]["numeric"]
    }


def _mask(df: pd.DataFrame, conditions: list[dict[str, Any]]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for cond in conditions:
        col, op, val = df[cond["feature"]], cond["op"], cond.get("value")
        if op == "eq":
            m = col == val
        elif op == "ne":
            m = col != val
        elif op == "gt":
            m = col > val
        elif op == "ge":
            m = col >= val
        elif op == "lt":
            m = col < val
        elif op == "le":
            m = col <= val
        else:  # in
            m = col.isin(val)
        mask &= m.fillna(False)
    return mask


def _reflect(values: pd.Series, lo: float, hi: float) -> pd.Series:
    """Fold values that cross a limit back inside it, so shifted data does not pile up on
    the boundary (clipping would create an artificial spike at, say, age 17)."""
    out = values.copy()
    for _ in range(3):
        out = out.where(out >= lo, 2 * lo - out)
        out = out.where(out <= hi, 2 * hi - out)
    return out.clip(lo, hi)


def _finish_numeric(series: pd.Series, col: str) -> pd.Series:
    out = series
    if col in LIMITS:
        out = _reflect(out, *LIMITS[col])
    if col in NON_NEGATIVE:
        out = out.clip(lower=0)
    if col in INTEGER_FEATURES:
        out = out.round()
    return out.astype(float)


def apply_effects(
    window: pd.DataFrame,
    effects: list[dict[str, Any]],
    intensity: float,
    stats: dict[str, tuple[float, float]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    if intensity <= 0 or not effects:
        return window
    out = window.copy()
    for eff in effects:
        col = eff["feature"]
        if eff["type"] == "shift_std":
            _, std = stats[col]
            out[col] = _finish_numeric(out[col] + eff["amount"] * intensity * std, col)
        elif eff["type"] == "scale_std":
            mean, _ = stats[col]
            factor = 1 + (eff["amount"] - 1) * intensity
            out[col] = _finish_numeric(mean + (out[col] - mean) * factor, col)
        elif eff["type"] == "swap_category":
            share = min(1.0, float(eff.get("share", 1.0)) * intensity)
            hit = (out[col] == eff["from"]) & (rng.random(len(out)) < share)
            out[col] = out[col].astype(object)
            out.loc[hit, col] = eff["to"]
    return out


def apply_label_effects(
    window: pd.DataFrame,
    effects: list[dict[str, Any]],
    intensity: float,
    rng: np.random.Generator,
    target: str = "income",
) -> tuple[pd.DataFrame, int]:
    """Returns the window and how many labels actually changed."""
    if intensity <= 0 or not effects:
        return window, 0
    out = window.copy()
    before = out[target].to_numpy().copy()
    for eff in effects:
        rate = min(1.0, float(eff["rate"]) * intensity)
        hit = _mask(out, eff.get("when", [])) & (rng.random(len(out)) < rate)
        out.loc[hit, target] = int(eff["value"])
    return out, int((out[target].to_numpy() != before).sum())


def scale_effects(effects: list[dict[str, Any]], strength: float) -> list[dict[str, Any]]:
    """Scale effect sizes by ``strength`` (shift amount, scale distance from 1, share)."""
    scaled = []
    for eff in effects:
        e = dict(eff)
        if e["type"] == "shift_std":
            e["amount"] = e["amount"] * strength
        elif e["type"] == "scale_std":
            e["amount"] = 1 + (e["amount"] - 1) * strength
        elif e["type"] == "swap_category":
            e["share"] = min(1.0, float(e.get("share", 1.0)) * strength)
        scaled.append(e)
    return scaled


def scale_label_effects(effects: list[dict[str, Any]], strength: float) -> list[dict[str, Any]]:
    return [dict(e, rate=min(1.0, float(e["rate"]) * strength)) for e in effects]
