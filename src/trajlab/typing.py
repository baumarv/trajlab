# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Type aliases used across the package.

The aliases name the recurring table layouts; the column schemas are described here once and referred to from the
function docstrings. Column names and units follow ``trajlab.conventions``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeAlias

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd

#: Trajectory samples in the pipeline schema: one row per vehicle and time step. Core columns (``conventions``):
#: ``id``, ``datum`` (timestamp), ``pos_lon`` [m] along the reference line in travel direction, ``pos_lat`` [m] to
#: the left of it, ``speed`` [km/h], ``acceleration`` [m/s^2], ``lane`` (0 = auxiliary or ramp lane, 1 = rightmost
#: main lane, -1 = not assigned), ``class`` (canonical vehicle class), ``length`` [m], ``orientation`` (+1 / -1).
TrackFrame: TypeAlias = pd.DataFrame
#: Lane-change events: one row per detected lane change, with ``id``, ``time_start``, ``time_lc``, ``time_end``,
#: ``lane_start``, ``lane_end``, ``lc_direction`` (+1 left, -1 right) and the kinematics at start, crossing and end.
EventFrame: TypeAlias = pd.DataFrame
#: Raw trajectories of one recording as returned by the dataset readers (``trajlab.io.readers``): one
#: row per vehicle and time step with ``id``, ``datum``, ``class``, ``length`` [m] and either road-aligned
#: ``pos_lon`` / ``pos_lat`` [m] (``attrs["coordinates"] == "road"``) or planar x / y [m] as ``geometry``
#: (``attrs["coordinates"] == "planar"``).
RawFrame: TypeAlias = gpd.GeoDataFrame
#: One-dimensional float array.
FloatArray: TypeAlias = npt.NDArray[np.float64]
#: Integer array.
IntArray: TypeAlias = npt.NDArray[np.int64]
#: Boolean array.
BoolArray: TypeAlias = npt.NDArray[np.bool_]
#: A path given by the caller.
PathLike: TypeAlias = Path | str
#: Driving direction of a recording: +1 / -1 (``orientation``).
Direction: TypeAlias = Literal[1, -1]
