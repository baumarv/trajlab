# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Per-step neighbours on any lane column, built on ``analysis.interactions.surroundings.compute_surroundings``.

The merge analysis runs on lanes from different sources (pipeline, provider, map, lane drop). The neighbours are
taken from ``compute_surroundings`` on the analysis frame's own (cleaned) lane column, keyed by the integer grid
step ``tk`` (10 Hz), so that ``*_left`` of a vehicle on lane 0 is the vehicle ahead of / behind it on lane 1, with
the pipeline's tie rule (a vehicle exactly level counts as rear neighbour). This replaces the per-frame search of
the earlier field merge table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.analysis.interactions.surroundings import compute_surroundings


def step_surroundings(traj: pd.DataFrame) -> pd.DataFrame:
    """Find the neighbours of every row of an analysis frame.

    Args:
        traj: Analysis frame (``events.merge_table.trajectory_frame``); used are ``vid`` (str), ``tk`` (int grid
            step), ``lane`` (int), ``x`` [m], ``v`` [m/s], ``length`` [m] and ``datum``.

    Returns:
        Frame indexed by ``(vid, tk)`` with ``id_<pos>`` (str or None) and ``clearance_<pos>`` [m] for the six
        positions of ``compute_surroundings`` (front, rear, front_left, rear_left, front_right, rear_right; the
        surroundings columns of ``docs/output_format.md``).
    """
    frame = pd.DataFrame(
        {
            C.ID: traj["vid"].to_numpy(),
            "tk": traj["tk"].to_numpy(),
            C.TIME: traj["datum"].to_numpy(),
            C.LANE: traj["lane"].to_numpy(dtype=np.int64),
            C.POS_LON: traj["x"].to_numpy(dtype=float),
            C.SPEED: traj["v"].to_numpy(dtype=float) * C.KMH_PER_MPS,
            C.LENGTH: traj["length"].to_numpy(dtype=float),
        }
    )
    # a vehicle with a duplicated grid step (should not happen on a resampled output) keeps its first sample
    frame = frame.drop_duplicates([C.ID, "tk"])
    sur = compute_surroundings(frame, time_col_seconds="tk", lane_col=C.LANE)
    keep = [C.ID, "tk"] + [f"id_{p}" for p in C.NEIGHBOUR_POSITIONS] + [f"clearance_{p}" for p in C.NEIGHBOUR_POSITIONS]
    sur = sur[[c for c in keep if c in sur.columns]].rename(columns={C.ID: "vid"})
    return sur.set_index(["vid", "tk"]).sort_index()


def neighbour_on_lane(sur_row: pd.Series | None, subject_lane: int, target_lane: int, side: str) -> str | None:
    """Return the vehicle ahead of or behind a subject on a given lane.

    Only the subject's own lane and its two neighbour lanes are known.

    Args:
        sur_row: Row of ``step_surroundings`` for the subject at one step, or None.
        subject_lane: Lane of the subject.
        target_lane: Lane on which the neighbour is looked for.
        side: ``"front"`` for the vehicle ahead, ``"rear"`` for the vehicle behind.

    Returns:
        The neighbour's ID; None without a row, for a lane farther than one away or when there is no neighbour.
    """
    if sur_row is None:
        return None
    offset = int(target_lane) - int(subject_lane)
    pos = {0: side, 1: f"{side}_left", -1: f"{side}_right"}.get(offset)
    if pos is None:
        return None
    value = sur_row.get(f"id_{pos}")
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return value
