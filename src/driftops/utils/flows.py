"""Optional Prefect wrapper.

Set PREFECT_ENABLED=1 with Prefect installed and long steps run as Prefect tasks;
otherwise the decorator returns the plain function, so nothing depends on Prefect.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any


def task(fn: Callable[..., Any]) -> Callable[..., Any]:
    if os.environ.get("PREFECT_ENABLED") != "1":
        return fn
    try:
        from prefect import task as prefect_task
    except ImportError:
        return fn
    return prefect_task(fn)
