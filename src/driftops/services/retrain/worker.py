"""Retrain worker: policy, challenger training, validation, promotion, live check, rollback.

Each tick it
  1. handles manual requests from the app (retrain now, roll back now),
  2. feeds newly analysed windows to the policy,
  3. while collecting, checks whether enough labelled rows have arrived and trains,
  4. after a promotion, checks the new model on fresh live labels and rolls back if the
     old champion would have done better on those same rows.

Run: python -m driftops.services.retrain.worker
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
from sklearn.metrics import f1_score

from driftops.config import all_features, params
from driftops.model.profile import build_profile
from driftops.model.registry import CHALLENGER, CHAMPION, PREVIOUS, promote, rollback
from driftops.services.references import ACTIVE, activate_reference, save_reference
from driftops.services.references import PREVIOUS as REF_PREVIOUS
from driftops.services.retrain import challenger as ch
from driftops.services.retrain.policy import (
    PolicyState,
    after_attempt,
    after_verification,
    labels_ready,
    observe_window,
)
from driftops.store.control import ControlStore
from driftops.store.predictions import PredictionStore
from driftops.utils.flows import task

log = logging.getLogger(__name__)
STATE = "policy.state"
ATTEMPTS = "retrain.attempts"
PROGRESS = "retrain.progress"
REQ_RETRAIN = "request.retrain"
REQ_ROLLBACK = "request.rollback"
PAUSED = "system.paused"
AUTO = "retrain.auto"


class RetrainWorker:
    def __init__(
        self,
        predictions: PredictionStore,
        control: ControlStore,
        registry,
        api,
        base_reference: pd.DataFrame,
        reference_dir,
        algorithm: str | None = None,
        seed: int = 42,
    ) -> None:
        self.predictions = predictions
        self.control = control
        self.registry = registry
        self.api = api
        self.base = base_reference
        self.reference_dir = reference_dir
        self.algorithm = algorithm
        self.seed = seed

    # state ------------------------------------------------------------------------------
    def state(self) -> PolicyState:
        return PolicyState.from_dict(self.control.get(STATE))

    def save(self, state: PolicyState) -> None:
        self.control.set(STATE, state.as_dict())
        self.control.set("loop.stage", state.stage)

    def emit(self, type_: str, caption: str, window_id: int | None = None, **payload: Any):
        log.info("%s: %s", type_, caption)
        return self.control.emit(type_, caption, window_id, **payload)

    # main loop --------------------------------------------------------------------------
    def tick(self) -> None:
        if self.control.get(PAUSED):
            self.control.heartbeat("retrain", "paused")
            return
        state = self.state()
        if self.control.pop(REQ_ROLLBACK):
            self.do_rollback(state, "You asked for a rollback.")
        if self.control.pop(REQ_RETRAIN):
            self.attempt(state, manual=True)
        for window in self.control.windows(after_id=state.last_window):
            state, events = observe_window(state, window)
            for ev in events:
                self.emit(ev["type"], ev["caption"], window["id"], stage=state.stage)
        auto = self.control.get(AUTO, True)
        if state.stage == "collecting":
            have = self.predictions.count(labeled_only=True, since_id=state.onset_log_id - 1)
            need = params()["policy"]["min_labeled_rows"]
            self.progress(have, need, state)
            if labels_ready(state, have) and auto:
                self.attempt(state)
        if state.stage == "verifying":
            self.verify(state)
        self.save(state)
        self.control.heartbeat("retrain", "ok", stage=state.stage, auto=auto)

    def progress(self, have: int, need: int, state: PolicyState) -> None:
        old = self.control.get(PROGRESS) or {}
        self.control.set(PROGRESS, {"have": have, "need": need, "onset": state.onset_window})
        step = need // 4 or 1
        if have // step != old.get("have", -1) // step and have < need:
            self.emit(
                "collecting_labels",
                f"Waiting for labelled data: {min(have, need):,} of {need:,} rows since drift "
                f"began.",
                state.last_window,
                have=have,
                need=need,
            )

    # retraining -------------------------------------------------------------------------
    @task
    def attempt(self, state: PolicyState, manual: bool = False) -> dict[str, Any] | None:
        need = params()["policy"]["min_labeled_rows"]
        if manual and state.onset_log_id is None:
            last = self.predictions.max_id()
            labeled = self.predictions.frame(max(1, last - 4 * need), last, labeled_only=True)
            labeled = labeled.tail(need)
        else:
            labeled = self.predictions.frame(state.onset_log_id, labeled_only=True)
        if len(labeled) < 200:
            self.emit("kept", "Retraining skipped: fewer than 200 labelled rows are available.")
            return None
        state.stage = "training"
        self.save(state)
        recent, validation = ch.split_recent(labeled)
        champ_version = self.registry.resolve(CHAMPION)
        champion = self.registry.load(champ_version)
        algorithm = self.algorithm or ch.ALGORITHMS.get(
            type(champion.named_steps["clf"]).__name__, "gradient_boosting"
        )
        rec = ch.recipe(self.control.get("retrain.recipe"))
        why = "manual request" if manual else f"drift since window {state.onset_window}"
        self.emit(
            "training_started",
            f"Training a challenger on {len(recent):,} recent rows plus "
            f"{rec['reference_rows']:,} older rows ({why}).",
            state.last_window,
            recipe=rec,
        )
        start = time.perf_counter()
        model, sizes = ch.train(recent, self.base, algorithm, rec, self.seed)
        seconds = time.perf_counter() - start
        result = ch.validate(champion, model, validation)
        version = self.registry.register(
            model,
            recent[all_features()].head(20),
            {"recipe": rec["name"], "algorithm": algorithm, **sizes},
            {
                "validation_f1": result.challenger_f1,
                "champion_validation_f1": result.champion_f1,
                "train_seconds": round(seconds, 2),
            },
            build_profile(recent.rename(columns={"label": "income"})),
            {
                "role": "challenger",
                "algorithm": type(model.named_steps["clf"]).__name__,
                "trained_on": f"rows {int(recent['id'].min())}-{int(recent['id'].max())}",
            },
        )
        self.registry.set_alias(CHALLENGER, version)
        self.emit(
            "challenger_trained",
            f"Challenger v{version} trained in {seconds:.1f} s.",
            state.last_window,
            version=version,
            seconds=round(seconds, 2),
        )
        record = {
            "ts": time.time(),
            "window": state.last_window,
            "onset_window": state.onset_window,
            "champion": champ_version,
            "challenger": version,
            "manual": manual,
            "recipe": rec["name"],
            "old_reference_id": self.control.get(ACTIVE),
            **result.as_dict(),
        }
        try:
            record["details"] = ch.attempt_details(
                champion,
                model,
                validation,
                recent,
                self.base,
                rec,
                self.explain_features(state),
            )
        except Exception:  # the page degrades gracefully without details
            log.exception("could not compute attempt details")
        self.emit("validation_result", result.reason, state.last_window, **record)
        if result.promote:
            promote(self.registry, version)
            reload = self.api.reload()
            self.emit(
                "promoted",
                f"Model v{version} is now the champion (v{champ_version} kept as the fallback).",
                state.last_window,
                version=version,
                previous=champ_version,
                reload=reload,
            )
            new_ref = labeled.rename(columns={"label": "income"})
            new_ref = new_ref[all_features() + ["income"]].copy()
            new_ref["probability"] = model.predict_proba(new_ref[all_features()])[:, 1]
            ref_id = save_reference(
                self.control,
                new_ref,
                "promotion",
                self.reference_dir,
                version,
                f"Rows since drift began, used to train v{version}",
            )
            record["new_reference_id"] = ref_id
            record["promoted_after_window"] = state.last_window
            self.emit(
                "reference_swapped",
                f"Drift is now measured against the {len(new_ref):,} rows collected since "
                f"drift began.",
                state.last_window,
                reference_id=ref_id,
            )
            state.promoted_version, state.old_version = version, champ_version
            after_attempt(state, True, self.predictions.max_id())
            self.emit(
                "verify_started",
                f"Checking v{version} on the next {params()['retrain']['post_check_rows']:,} "
                f"live labelled rows.",
                state.last_window,
            )
        else:
            self.emit("kept", f"Keeping v{champ_version}. {result.reason}", state.last_window)
            after_attempt(state, False, None)
        attempts = self.control.get(ATTEMPTS, [])
        attempts.append(record)
        self.control.set(ATTEMPTS, attempts[-50:])
        self.save(state)
        return record

    def explain_features(self, state: PolicyState) -> list[str]:
        """The features that changed most when drift was confirmed (top 3 by PSI)."""
        for wid in (state.onset_window, state.last_window):
            w = self.control.window(wid) if wid else None
            if w and w["result"]["top_features"]:
                return [t["feature"] for t in w["result"]["top_features"][:3]]
        return ["age", "marital_status", "education_num"]

    # post-promotion check ---------------------------------------------------------------
    def verify(self, state: PolicyState) -> None:
        need = params()["retrain"]["post_check_rows"]
        rows = self.predictions.frame(state.verify_from_log_id + 1, labeled_only=True)
        rows = rows[rows["model_version"].astype(str) == str(state.promoted_version)]
        self.control.set(PROGRESS, {"have": len(rows), "need": need, "verifying": True})
        if len(rows) < need:
            return
        rows = rows.head(need)
        y = rows["label"].astype(int)
        new_f1 = float(f1_score(y, rows["prediction"].astype(int), zero_division=0))
        old_model = self.registry.load(state.old_version)
        old_pred = (old_model.predict_proba(rows[all_features()])[:, 1] >= 0.5).astype(int)
        old_f1 = float(f1_score(y, old_pred, zero_division=0))
        detail = {
            "new_version": state.promoted_version,
            "old_version": state.old_version,
            "new_f1": round(new_f1, 4),
            "old_f1": round(old_f1, 4),
            "rows": len(rows),
        }
        attempts = self.control.get(ATTEMPTS, [])
        if attempts:
            attempts[-1]["live_check"] = detail
            self.control.set(ATTEMPTS, attempts)
        if new_f1 < old_f1:
            self.do_rollback(
                state,
                f"Live check failed: v{state.promoted_version} scored F1 {new_f1:.3f} on "
                f"{len(rows):,} new rows, v{state.old_version} would have scored {old_f1:.3f}.",
                detail,
            )
        else:
            self.emit(
                "verify_passed",
                f"Live check passed: v{state.promoted_version} F1 {new_f1:.3f} vs "
                f"v{state.old_version} {old_f1:.3f} on the same {len(rows):,} rows.",
                state.last_window,
                **detail,
            )
            after_verification(state, rolled_back=False)

    def do_rollback(self, state: PolicyState, reason: str, detail: dict | None = None) -> None:
        if self.registry.resolve(PREVIOUS) is None:
            self.emit("rollback_failed", "Nothing to roll back to: no previous model exists.")
            return
        current = self.registry.resolve(CHAMPION)
        back_to = rollback(self.registry)
        reload = self.api.reload()
        previous_ref = self.control.get(REF_PREVIOUS)
        if previous_ref is not None and previous_ref != self.control.get(ACTIVE):
            activate_reference(self.control, previous_ref)
        self.emit(
            "rolled_back",
            f"{reason} Rolled back from v{current} to v{back_to}.",
            state.last_window,
            from_version=current,
            to_version=back_to,
            reload=reload,
            **(detail or {}),
        )
        after_verification(state, rolled_back=True)
        self.save(state)


def main() -> None:
    from driftops.config import SPLITS_DIR
    from driftops.data.io import read_frame
    from driftops.model.registry import MlflowRegistry
    from driftops.services.api_client import InferenceClient
    from driftops.services.settings import settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s retrain %(message)s")
    s = settings()
    worker = RetrainWorker(
        PredictionStore(s.predictions_db),
        ControlStore(s.control_db),
        MlflowRegistry(s.model_name),
        InferenceClient(s.inference_url),
        read_frame(SPLITS_DIR / "reference.parquet"),
        s.reference_dir,
    )
    log.info("retrain worker started")
    while True:
        try:
            worker.tick()
        except Exception:
            log.exception("retrain tick failed; retrying")
            worker.control.heartbeat("retrain", "error")
        time.sleep(s.retrain_interval)


if __name__ == "__main__":
    main()
