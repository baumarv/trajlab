# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Physically impossible states between vehicles of one lane.

On an analysis frame (``vid``, ``tk``, ``lane``, ``x``, ``length``; one direction, ``x`` along travel):

* ``overlaps``: per frame and lane, consecutive vehicles whose bounding boxes overlap (net gap below ``-tol_m``);
* ``same_lane_overtakes``: order swaps of two vehicles that stay on the same lane in consecutive frames (a vehicle
  passes another without leaving the lane).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trajlab import conventions as C


def overlaps(traj: pd.DataFrame, tol_m: float = 0.0) -> pd.DataFrame:
    """Find consecutive same-lane vehicles whose bounding boxes overlap.

    Args:
        traj: Analysis frame (``events.merge_table.trajectory_frame``) with ``vid``, ``tk``, ``lane``, ``x`` [m] and
            optionally ``length`` [m] (4.5 m when missing); unassigned rows (lane below 0) are ignored.
        tol_m: Overlap tolerated [m].

    Returns:
        One row per overlapping pair: ``tk``, ``lane``, ``back`` and ``front`` (vehicle IDs) and ``gap`` (net gap,
        below ``-tol_m``) [m].
    """
    d = traj[traj["lane"] >= 0].sort_values(["tk", "lane", "x"])
    L = d["length"].to_numpy(dtype=float) if "length" in d else np.full(len(d), C.DEFAULT_VEHICLE_LENGTH_M)
    x = d["x"].to_numpy(dtype=float)
    same = (d["tk"].to_numpy()[1:] == d["tk"].to_numpy()[:-1]) & (d["lane"].to_numpy()[1:] == d["lane"].to_numpy()[:-1])
    gap = (x[1:] - 0.5 * L[1:]) - (x[:-1] + 0.5 * L[:-1])
    m = same & (gap < -tol_m)
    idx = np.flatnonzero(m)
    return pd.DataFrame(
        {
            "tk": d["tk"].to_numpy()[idx],
            "lane": d["lane"].to_numpy()[idx],
            "back": d["vid"].to_numpy()[idx],
            "front": d["vid"].to_numpy()[idx + 1],
            "gap": gap[idx],
        }
    )


def same_lane_overtakes(traj: pd.DataFrame) -> pd.DataFrame:
    """Find order swaps of two vehicles that stay on the same lane between consecutive steps.

    Args:
        traj: Analysis frame (``events.merge_table.trajectory_frame``) with ``vid``, ``tk``, ``lane`` and
            ``x`` [m].

    Returns:
        One row per swap with ``tk``, ``lane``, ``a`` and ``b``: ``a`` was behind ``b`` at ``tk - 1`` and is ahead
        at ``tk``, both on ``lane`` in both steps.
    """
    d = traj[traj["lane"] >= 0][["vid", "tk", "lane", "x"]]
    nxt = d.assign(tk=d["tk"] - 1)
    m = d.merge(nxt, on=["vid", "tk"], suffixes=("", "_n"))
    m = m[m["lane"] == m["lane_n"]]
    rows = []
    for (tk, lane), g in m.groupby(["tk", "lane"], sort=False):
        if len(g) < 2:
            continue
        o0 = g.sort_values("x")["vid"].to_numpy()
        o1 = g.sort_values("x_n")["vid"].to_numpy()
        if (o0 == o1).all():
            continue
        pos1 = {v: i for i, v in enumerate(o1)}
        for i in range(len(o0) - 1):
            a, b = o0[i], o0[i + 1]
            if pos1[a] > pos1[b]:
                rows.append({"tk": int(tk) + 1, "lane": int(lane), "a": a, "b": b})  # type: ignore[call-overload]  # groupby keys are typed as Hashable
    return pd.DataFrame(rows, columns=["tk", "lane", "a", "b"])
