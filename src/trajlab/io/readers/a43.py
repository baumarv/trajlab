# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""RWTH A43 reader (drone, Muenster): road-aligned, 10 Hz, no lane information.

Main function: ``read_a43``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import _road_frame, canonical_class

logger = logging.getLogger(__name__)


def read_a43(
    path: Path | str, base_timestamp: pd.Timestamp | None = None, time_window_s: tuple[float, float] | None = None
) -> gpd.GeoDataFrame:
    """Read one direction file of the RWTH A43 Münster drone data (``DroneData*CSV_*.csv``), road-aligned.

    The files give ``x`` along the road in the direction of travel and ``y`` across it (positive to the left:
    heavy vehicles have the smallest ``y``), 10 Hz. No lane information. The time of each row is the first
    ``ttimestamp`` minus its ``tseconds`` plus the row's ``tseconds`` (rounded to ms).

    Args:
        path: The CSV file of one direction.
        base_timestamp: Not used (``ttimestamp`` gives the absolute time); kept for the common reader signature.
        time_window_s: Optional ``(t0, t1)`` in ``tseconds`` [s] to read a part only (``t0 <= t < t1``).

    Returns:
        Road-aligned ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of
        ``docs/readers.md``, ``pos_lon`` / ``pos_lat`` shifted to start at 0) with ``class_provider`` and ``width``
        [m]; no lane ground truth. ``attrs["frame_rate"] = 10.0``.
    """
    df = pd.read_csv(path, usecols=["tseconds", "ttimestamp", "ID", "VehicleCategory", "Length", "Width", "x", "y"])
    if time_window_s is not None:
        df = df[(df["tseconds"] >= time_window_s[0]) & (df["tseconds"] < time_window_s[1])]
    t0 = pd.to_datetime(df["ttimestamp"].iloc[0], format="mixed") - pd.to_timedelta(
        float(df["tseconds"].iloc[0]), unit="s"
    )
    out = pd.DataFrame(
        {
            C.ID: df["ID"].astype(np.int64).to_numpy(),
            C.TIME: (t0 + pd.to_timedelta(df["tseconds"].round(3), unit="s")).to_numpy(),
            C.POS_LON: df["x"].to_numpy(dtype=float),
            C.POS_LAT: df["y"].to_numpy(dtype=float),
            C.CLASS: [canonical_class(c) for c in df["VehicleCategory"]],
            C.CLASS_PROVIDER: df["VehicleCategory"].to_numpy(),
            C.LENGTH: df["Length"].to_numpy(dtype=float),
            C.WIDTH: df["Width"].to_numpy(dtype=float),
        }
    )
    return _road_frame(out, "RWTH A43", {"frame_rate": 10.0})
