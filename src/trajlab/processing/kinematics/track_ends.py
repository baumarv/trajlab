# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Cut the track ends after the kinematic reconstruction (page 05 of the pipeline steps 01-10).

``trim_track_ends`` removes the ends whose acceleration Step 1 of Montanino & Punzo left outside its outlier
bounds, ``trim_track_ends_fixed`` a fixed time at both ends (the start-up transient of a zero-phase filter).
``reconstruct_kinematics`` calls both when its parameters ask for it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import EPS
from trajlab.typing import TrackFrame


def trim_track_ends(
    df: TrackFrame, max_depth_s: float, a_min: float, a_max: float
) -> tuple[TrackFrame, dict[str, int]]:
    """Cut the track ends whose acceleration Step 1 of Montanino & Punzo left outside its outlier bounds.

    Step 1 never moves the first or last position of a track (the spline
    needs reference points on both sides), so outliers at the track ends stay
    in the output. Per track and end, all rows up to and including the
    deepest row within ``max_depth_s`` of that end whose acceleration lies
    outside ``[a_min, a_max]`` are removed; tracks without such rows are
    unchanged. Interior rows are never touched.

    Args:
        df: Samples with ``id``, ``datum`` and ``acceleration`` [m/s^2].
        max_depth_s: Depth [s] from each track end that is searched.
        a_min: Lower acceleration bound [m/s^2] (Step 1 deceleration threshold).
        a_max: Upper acceleration bound [m/s^2] (Step 1 acceleration threshold).

    Returns:
        ``(df, report)``: the remaining rows (original order and index) and ``rows_removed``, ``ends_cut``,
        ``tracks_removed``.
    """
    if df.empty:
        return df, {"rows_removed": 0, "ends_cut": 0, "tracks_removed": 0}
    d = df.sort_values([C.ID, C.TIME])
    g = d.groupby(C.ID)[C.TIME]
    t_start = (d[C.TIME] - g.transform("min")).dt.total_seconds().to_numpy()
    t_end = (g.transform("max") - d[C.TIME]).dt.total_seconds().to_numpy()
    a = d[C.ACCELERATION].to_numpy(dtype=float)
    bad = (a < a_min) | (a > a_max)
    ids = d[C.ID].to_numpy()
    keep = np.ones(len(d), dtype=bool)
    ends = 0
    for t_rel, sign in ((t_start, 1), (t_end, -1)):
        hit = bad & (t_rel <= max_depth_s + EPS)
        if not hit.any():
            continue
        depth = pd.Series(t_rel[hit]).groupby(ids[hit]).max()
        lim = pd.Series(ids).map(depth).to_numpy(dtype=float)
        keep &= ~(t_rel <= lim)  # NaN (track without an outlier at this end) keeps the row
        ends += len(depth)
    out = d[keep]
    report = {"rows_removed": int((~keep).sum()), "ends_cut": int(ends),
              "tracks_removed": int(d[C.ID].nunique() - out[C.ID].nunique())}  # fmt: skip
    return df[df.index.isin(out.index)], report


def trim_track_ends_fixed(df: TrackFrame, cut_s: float) -> TrackFrame:
    """Drop a fixed time at both ends of every track (the start-up transient of a reconstruction).

    Args:
        df: Samples with ``id`` and ``datum`` (a ``TrackFrame``).
        cut_s: Time [s] removed at each track end.

    Returns:
        The rows at least ``cut_s`` from both ends of their track (original order and index); tracks shorter than
        ``2 * cut_s`` vanish.
    """
    t = pd.to_datetime(df[C.TIME])
    t0, t1 = t.groupby(df[C.ID]).transform("min"), t.groupby(df[C.ID]).transform("max")
    cut = pd.Timedelta(seconds=float(cut_s))
    return df[(t - t0 >= cut) & (t1 - t >= cut)]


__all__ = ["trim_track_ends", "trim_track_ends_fixed"]
