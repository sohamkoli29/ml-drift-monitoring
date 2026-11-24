"""Retraining policy as a small, pure state machine.

Stages (also the stages of the loop circuit in the app):
  watching    measure drift on each window
  collecting  drift confirmed; wait for enough labelled rows since drift began
  training    train a challenger (the worker does the work, then calls ``after_attempt``)
  verifying   a challenger was promoted; wait for live labels to confirm it

Trigger: a qualifying window is one with severity medium or worse where enough detectors
agree. With ``agreement_mode: applicable`` the requirement is min(2, number of detectors
that can see a flagged feature), so drift that only touches categorical features (which
only PSI can see) can still trigger. Trigger on one HIGH qualifying window, or on 3
qualifying windows in a row. After an attempt, wait 3 windows; after a rollback, 10.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from driftops.config import params


@dataclass
class PolicyState:
    stage: str = "watching"
    streak: int = 0
    streak_start_window: int | None = None
    streak_start_log_id: int | None = None
    cooldown_until: int = 0
    onset_window: int | None = None
    onset_log_id: int | None = None
    last_window: int = 0
    last_reason: str = "Waiting for the first window."
    verify_from_log_id: int | None = None
    promoted_version: str | None = None
    old_version: str | None = None
    attempts: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PolicyState:
        if not data:
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def required_agreement(n_applicable: int) -> int:
    cfg = params()["policy"]
    if cfg.get("agreement_mode", "applicable") == "applicable":
        return max(1, min(cfg["min_agreeing"], n_applicable))
    return cfg["min_agreeing"]


def qualifies(window: dict[str, Any]) -> tuple[bool, str]:
    if window["severity"] == "none":
        return False, "PSI sees no meaningful change."
    need = required_agreement(window["n_applicable"])
    if window["n_agreeing"] < need:
        return False, (
            f"Only {window['n_agreeing']} of the {window['n_applicable']} methods that can see "
            f"the change agree; {need} needed."
        )
    return True, f"{window['n_agreeing']} of {window['n_applicable']} methods agree."


def observe_window(state: PolicyState, window: dict[str, Any]) -> tuple[PolicyState, list[dict]]:
    """Feed one analysed window. Returns the new state and events to emit."""
    cfg = params()["policy"]
    events: list[dict] = []
    wid = window["id"]
    state.last_window = wid
    ok, why = qualifies(window)
    if ok:
        if state.streak == 0:
            state.streak_start_window = wid
            state.streak_start_log_id = window["start_id"]
        state.streak += 1
    else:
        state.streak = 0
        state.streak_start_window = None
        state.streak_start_log_id = None

    if state.stage != "watching":
        state.last_reason = f"Window {wid}: {why} Already {state.stage}."
        return state, events
    if wid < state.cooldown_until:
        left = state.cooldown_until - wid
        state.last_reason = f"Window {wid}: {why} Cooling down for {left} more window(s)."
        if ok:
            events.append({"type": "cooldown", "caption": state.last_reason})
        return state, events
    high = ok and window["severity"] == "high" and cfg["high_once"]
    if high or state.streak >= cfg["medium_streak"]:
        state.stage = "collecting"
        state.onset_window = state.streak_start_window
        state.onset_log_id = state.streak_start_log_id
        trigger = "one high-severity window" if high else f"{state.streak} windows in a row"
        state.last_reason = (
            f"Window {wid}: drift confirmed ({trigger}; {why}) Collecting labelled data "
            f"since window {state.onset_window}."
        )
        events.append({"type": "retrain_triggered", "caption": state.last_reason})
    elif ok:
        need = cfg["medium_streak"] - state.streak
        state.last_reason = (
            f"Window {wid}: medium drift ({why}) {need} more window(s) in a row will trigger."
        )
        events.append({"type": "drift_detected", "caption": state.last_reason})
    else:
        state.last_reason = f"Window {wid}: no trigger. {why}"
    return state, events


def labels_ready(state: PolicyState, labeled_since_onset: int) -> bool:
    return (
        state.stage == "collecting"
        and labeled_since_onset >= params()["policy"]["min_labeled_rows"]
    )


def after_attempt(state: PolicyState, promoted: bool, verify_from_log_id: int | None) -> None:
    cfg = params()["policy"]
    state.attempts += 1
    state.cooldown_until = state.last_window + cfg["cooldown_after_attempt"] + 1
    state.streak = 0
    if promoted:
        state.stage = "verifying"
        state.verify_from_log_id = verify_from_log_id
    else:
        state.stage = "watching"
        state.onset_window = state.onset_log_id = None


def after_verification(state: PolicyState, rolled_back: bool) -> None:
    cfg = params()["policy"]
    state.stage = "watching"
    state.verify_from_log_id = None
    state.onset_window = state.onset_log_id = None
    state.streak = 0
    if rolled_back:
        state.cooldown_until = state.last_window + cfg["cooldown_after_rollback"] + 1
