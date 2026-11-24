"""Make sure there is a champion model and an initial reference, once.

Runs at container start (the ``bootstrap`` service) or locally:
  python -m driftops.services.bootstrap
It trains and registers a model only if the registry has no champion.
"""

from __future__ import annotations

import logging

from driftops.config import SPLITS_DIR, all_features
from driftops.data.io import read_frame
from driftops.model.registry import CHAMPION, MlflowRegistry
from driftops.services.references import ACTIVE, INITIAL, save_reference
from driftops.services.settings import settings
from driftops.store.control import ControlStore

log = logging.getLogger(__name__)
INITIAL_VERSION = "model.initial_version"


def ensure_initial_reference(control: ControlStore, registry, reference_dir, frame=None) -> int:
    existing = control.get(ACTIVE)
    if existing is not None:
        return existing
    version = registry.resolve(CHAMPION)
    if version is None:
        raise RuntimeError("No champion model. Run `dvc repro` or the train step first.")
    if frame is None:
        frame = read_frame(SPLITS_DIR / "reference.parquet")
    frame = frame.drop(columns=["row_id"], errors="ignore").copy()
    model = registry.load(version)
    frame["probability"] = model.predict_proba(frame[all_features()])[:, 1]
    ref_id = save_reference(
        control, frame, "initial", reference_dir, version, "Training split of the first model"
    )
    control.set(INITIAL, ref_id)
    control.set(INITIAL_VERSION, version)
    control.emit(
        "reference_set",
        f"Monitoring starts against the training data of model v{version}.",
        reference_id=ref_id,
        model_version=version,
    )
    return ref_id


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = settings()
    registry = MlflowRegistry(s.model_name)
    if registry.resolve(CHAMPION) is None:
        if not (SPLITS_DIR / "reference.parquet").exists():
            from driftops.data import download, splits

            download.download()
            splits.main()
        from driftops.drift import calibrate
        from driftops.model import profile, train

        profile.main()
        train.main()
        if not calibrate.THRESHOLDS_PATH.exists():
            calibrate.main()
    control = ControlStore(s.control_db)
    ref_id = ensure_initial_reference(control, registry, s.reference_dir)
    print(f"bootstrap ok: champion v{registry.resolve(CHAMPION)}, reference {ref_id}")


if __name__ == "__main__":
    main()
