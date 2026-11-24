"""Cut the production pool into fixed-size windows.

A seed shuffles the pool, so different seeds give different windows; every seed still
draws from the same ~19,500 rows, so windows from different seeds are not independent.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def shuffled_windows(pool: pd.DataFrame, seed: int, size: int) -> Iterator[pd.DataFrame]:
    order = np.random.default_rng(seed).permutation(len(pool))
    for start in range(0, len(order) - size + 1, size):
        yield pool.iloc[order[start : start + size]].reset_index(drop=True)


def n_windows(pool: pd.DataFrame, size: int) -> int:
    return len(pool) // size
