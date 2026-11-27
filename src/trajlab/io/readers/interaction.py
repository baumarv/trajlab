# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""INTERACTION reader (DR_CHN_Merging_ZS; planar frame, lanes from the lanelet map).

Main function: ``read_interaction``; ``_read_interaction_like`` is shared with the MONA reader.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import _planar_frame, canonical_class

logger = logging.getLogger(__name__)

#: Time of ``timestamp_ms = 0``: INTERACTION gives no absolute time, so a fixed date (the year of publication)
#: keeps the timestamps reproducible.
INTERACTION_BASE_TIMESTAMP = pd.Timestamp("2019-01-01")


def _read_interaction_like(
    df: pd.DataFrame, source: str, base_timestamp: pd.Timestamp, frame_rate: float
) -> gpd.GeoDataFrame:
    """Convert a table with INTERACTION columns to the planar reader frame.

    Pedestrians and bicycles (``agent_type`` ``pedestrian/bicycle``) are dropped.

    Args:
        df: Rows with ``track_id``, ``timestamp_ms`` [ms], ``agent_type``, ``x`` / ``y`` [m], ``length`` /
            ``width`` [m].
        source: Dataset name stored in ``attrs["source"]``.
        base_timestamp: Timestamp of ``timestamp_ms = 0``.
        frame_rate: Frame rate of the dataset [Hz], stored in ``attrs["frame_rate"]``.

    Returns:
        Planar ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of ``docs/readers.md``) in
        local coordinates without CRS; no lane ground truth.
    """
    df = df[df["agent_type"].astype(str).str.lower() != "pedestrian/bicycle"]
    out = pd.DataFrame(
        {
            C.ID: df["track_id"].astype(np.int64).to_numpy(),
            C.TIME: base_timestamp + pd.to_timedelta(df["timestamp_ms"].to_numpy(), unit="ms"),
            C.CLASS: [canonical_class(c) for c in df["agent_type"]],
            C.CLASS_PROVIDER: df["agent_type"].to_numpy(),
            C.LENGTH: df["length"].to_numpy(dtype=float),
            C.WIDTH: df["width"].to_numpy(dtype=float),
        }
    )
    x, y = df["x"].to_numpy(dtype=float), df["y"].to_numpy(dtype=float)
    return _planar_frame(out, x, y, source, attrs={"frame_rate": frame_rate})


def read_interaction(path: Path | str, base_timestamp: pd.Timestamp = INTERACTION_BASE_TIMESTAMP) -> gpd.GeoDataFrame:
    """Read one INTERACTION track file (``vehicle_tracks_*.csv``; Zhan et al. 2019), planar local metres, 10 Hz.

    Lanes exist only in the lanelet2/OSM map of the scenario; no ``lane_gt``.

    Args:
        path: The track CSV.
        base_timestamp: Timestamp of ``timestamp_ms = 0``.

    Returns:
        Planar ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of ``docs/readers.md``) in
        local coordinates without CRS; ``attrs["frame_rate"] = 10.0``.
    """
    return _read_interaction_like(pd.read_csv(path), "INTERACTION", base_timestamp, frame_rate=10.0)
