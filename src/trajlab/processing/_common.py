# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Constants and the input check shared by the processing steps."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from trajlab import conventions as C

#: Numerical guard: rates [Hz] and times [s] closer than this are equal.
EPS = 1e-9

#: Column -> the entry function that adds it (named in the error of ``require_columns``).
PRODUCED_BY = {
    C.POS_LON: "project_to_reference_line",
    C.POS_LAT: "project_to_reference_line",
    C.SPEED: "reconstruct_kinematics",
    C.ACCELERATION: "reconstruct_kinematics",
    C.LANE: "estimate_lane_geometry",
    C.LANE_FIXED: "assign_lanes",
    C.ID_FRONT: "compute_surroundings",
}


def require_columns(df: pd.DataFrame, columns: Iterable[str], step: str) -> None:
    """Raise a clear error if ``df`` misses one of the input columns of a processing step.

    Args:
        df: Input of the step.
        columns: Columns the step needs.
        step: Name of the entry function, used in the message.

    Raises:
        ValueError: Naming the missing columns and, where known, the entry function that adds them, e.g.
            "assign_lanes requires column `lane` - run `estimate_lane_geometry` first".
    """
    missing = [col for col in columns if col not in df.columns]
    if not missing:
        return
    names = ", ".join(f"`{col}`" for col in missing)
    producers = list(dict.fromkeys(PRODUCED_BY[col] for col in missing if col in PRODUCED_BY))
    hint = f" - run {', '.join(f'`{p}`' for p in producers)} first" if producers else " - add it to the input"
    plural = "s" if len(missing) > 1 else ""
    raise ValueError(f"{step} requires column{plural} {names}{hint}")


__all__ = ["EPS", "PRODUCED_BY", "require_columns"]
