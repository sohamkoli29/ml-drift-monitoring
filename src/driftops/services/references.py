"""Reference sets: the data the monitor compares each window against.

The first reference is the training (reference) split. After a promotion the reference
becomes the rows collected after drift began (decision B), so the monitor stops alarming
about a change the new model has already learned. A rollback restores the previous one.
Each reference is a Parquet file plus a row in the control DB; ``reference.active`` in
the kv table says which one is in use.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from driftops.data.io import read_frame, write_frame
from driftops.store.control import ControlStore

ACTIVE = "reference.active"
PREVIOUS = "reference.previous"
INITIAL = "reference.initial"


def save_reference(
    control: ControlStore,
    frame: pd.DataFrame,
    kind: str,
    directory: Path,
    model_version: str | None = None,
    note: str = "",
    activate: bool = True,
) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f"pending_{kind}.parquet"
    write_frame(frame.reset_index(drop=True), tmp)
    ref_id = control.add_reference(kind, "", len(frame), model_version, note)
    final = directory / f"reference_{ref_id}.parquet"
    tmp.replace(final)
    with control.connect() as conn:
        conn.execute("UPDATE reference_sets SET path = ? WHERE id = ?", (final.name, ref_id))
    if activate:
        activate_reference(control, ref_id)
    return ref_id


def activate_reference(control: ControlStore, ref_id: int) -> None:
    current = control.get(ACTIVE)
    if current is not None and current != ref_id:
        control.set(PREVIOUS, current)
    control.set(ACTIVE, ref_id)


class ReferenceCache:
    """Loads the active reference and reloads only when it changes."""

    def __init__(self, control: ControlStore, directory: Path) -> None:
        self.control = control
        self.directory = directory
        self.ref_id: int | None = None
        self.frame: pd.DataFrame | None = None

    def get(self) -> tuple[int | None, pd.DataFrame | None]:
        active = self.control.get(ACTIVE)
        if active is None:
            return None, None
        if active != self.ref_id:
            row = self.control.reference(active)
            if row is None:
                return None, None
            self.frame = read_frame(self.directory / row["path"])
            self.ref_id = active
        return self.ref_id, self.frame
