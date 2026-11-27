# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""MONA reader (Munich, 25 Hz; planar local metres; corrupt positions dropped).

Main function: ``read_mona``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab.io.readers.interaction import _read_interaction_like

logger = logging.getLogger(__name__)

#: MONA rows farther than this from the median position are corrupt [m].
MONA_MAX_OFFSET_M = 1000.0
#: Time of ``timestamp_ms = 0``: MONA gives no absolute time, so a fixed placeholder date keeps the timestamps
#: reproducible.
MONA_BASE_TIMESTAMP = pd.Timestamp("2021-01-01")


def read_mona(
    path: Path | str,
    base_timestamp: pd.Timestamp = MONA_BASE_TIMESTAMP,
    time_window_s: tuple[float, float] | None = None,
) -> gpd.GeoDataFrame:
    """Read one MONA file (``trajectories.parquet``), planar local metres, 25 Hz; INTERACTION-like columns.

    Rows whose position is not finite or lies more than ``MONA_MAX_OFFSET_M`` from the median position are dropped
    (corrupt positions would break the principal axis the frame is oriented by).

    Args:
        path: The parquet file.
        base_timestamp: Timestamp of ``timestamp_ms = 0``.
        time_window_s: Optional ``(t0, t1)`` in seconds of ``timestamp_ms`` [s] to read a part only
            (``t0 <= t < t1``).

    Returns:
        Planar ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of ``docs/readers.md``) in
        local coordinates without CRS; ``attrs["frame_rate"] = 25.0``.
    """
    cols = ["track_id", "timestamp_ms", "agent_type", "x", "y", "length", "width"]
    df = pd.read_parquet(path, columns=cols)
    # corrupt positions (merge_001_002: x of NaN and +-1.5e308) break the principal axis the frame is oriented by:
    # drop rows whose position is not finite or lies more than MONA_MAX_OFFSET_M from the median
    xy = df[["x", "y"]].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", over="ignore"):
        ok = np.isfinite(xy).all(axis=1)
        ok[ok] = (np.abs(xy[ok] - np.median(xy[ok], axis=0)) < MONA_MAX_OFFSET_M).all(axis=1)
    if not ok.all():
        logger.info(f"MONA {Path(path).parent.name}: {int((~ok).sum())} rows with corrupt positions dropped")
        df = df[ok]
    if time_window_s is not None:
        df = df[(df["timestamp_ms"] >= 1000 * time_window_s[0]) & (df["timestamp_ms"] < 1000 * time_window_s[1])]
    return _read_interaction_like(df, "MONA", base_timestamp, frame_rate=25.0)
