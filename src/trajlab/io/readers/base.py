# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Shared reader conventions: canonical vehicle classes, road-aligned and planar frames, reference lines.

Every reader returns SI units, a road-related frame (``pos_lon`` along travel, ``pos_lat`` to the left), lane IDs
0 = auxiliary / ramp lane, 1 = rightmost main lane, -1 = not assigned, and canonical classes (``CANONICAL``)
which ``conventions`` groups into HGV and motorcycles.

All readers follow one pattern: read the dataset's files, rename the columns to the ``trajlab.conventions`` names
and convert the units (the dataset-specific part, in the reader module), then build the output frame with its
``attrs`` (shared, here).

Main functions: ``canonical_class`` and ``reference_line``; the frame builders ``_road_frame``,
``_road_frame_unshifted`` and ``_planar_frame`` (with ``_orientation``) are shared by the readers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from trajlab import conventions as C

logger = logging.getLogger(__name__)

#: One foot [m].
FT = 0.3048
#: Canonical vehicle classes of the readers (``Truck`` and ``Bus`` count as heavy vehicles in the pipeline).
CANONICAL = ("Car", "Van", "Truck", "Bus", "Motorcycle", "Other")
#: Provider class label (lower case) -> canonical class.
_CLASS_MAP = {
    "car": "Car",
    "passenger car": "Car",
    "auto": "Car",
    "automobile": "Car",
    "pedestrian/bicycle": "Other",
    "van": "Van",
    "medium vehicle": "Van",
    "light truck": "Van",
    "truck": "Truck",
    "heavy vehicle": "Truck",
    "semi-trailer truck": "Truck",
    "trailer": "Truck",
    "hgv": "Truck",
    "carwithtrailer": "Car",
    "bus": "Bus",
    "motorcycle": "Motorcycle",
    "motorbike": "Motorcycle",
    "bicycle": "Other",
    "pedestrian": "Other",
}


def canonical_class(label: object) -> str:
    """Map a dataset class label to a canonical class.

    Args:
        label: Provider label (any object; compared as stripped, lower-case string).

    Returns:
        One of ``CANONICAL``; unknown labels give ``"Other"``.
    """
    return _CLASS_MAP.get(str(label).strip().lower(), "Other")


def _road_frame(df: pd.DataFrame, source: str, attrs: Mapping[str, Any] | None = None) -> gpd.GeoDataFrame:
    """Build the road-aligned output frame of a reader, with ``pos_lon`` and ``pos_lat`` starting at 0.

    Shifts ``pos_lon`` and ``pos_lat`` to start at 0, then builds the frame as ``_road_frame_unshifted``.

    Args:
        df: Rows with ``id``, ``datum``, ``pos_lon`` [m] and ``pos_lat`` [m] (not modified).
        source: Dataset name stored in ``attrs["source"]``.
        attrs: Further ``attrs`` of the dataset (e.g. ``frame_rate``), added after ``coordinates`` and ``source``.

    Returns:
        GeoDataFrame with the shifted positions, a fresh index and ``attrs`` ``coordinates = "road"``, ``source``
        and ``attrs``.
    """
    df = df.copy()
    df[C.POS_LON] = df[C.POS_LON] - df[C.POS_LON].min()
    df[C.POS_LAT] = df[C.POS_LAT] - df[C.POS_LAT].min()
    return _road_frame_unshifted(df, source, attrs)


def _road_frame_unshifted(df: pd.DataFrame, source: str, attrs: Mapping[str, Any] | None = None) -> gpd.GeoDataFrame:
    """Build the road-aligned output frame of a reader whose positions already have a fixed origin.

    Sorts by ``id`` and ``datum`` and adds the point geometry ``(pos_lon, pos_lat)`` without CRS.

    Args:
        df: Rows with ``id``, ``datum``, ``pos_lon`` [m] and ``pos_lat`` [m] (not modified).
        source: Dataset name stored in ``attrs["source"]``.
        attrs: Further ``attrs`` of the dataset (e.g. ``frame_rate``), added after ``coordinates`` and ``source``.

    Returns:
        GeoDataFrame with a fresh index and ``attrs`` ``coordinates = "road"``, ``source`` and ``attrs``.
    """
    df = df.sort_values([C.ID, C.TIME]).reset_index(drop=True)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[C.POS_LON], df[C.POS_LAT]))
    gdf.attrs.update({"coordinates": "road", "source": source, **(attrs or {})})
    return gdf


def _orientation(ids: pd.Series, x: np.ndarray, y: np.ndarray) -> pd.Series:
    """Return +1 / -1 per row: the sign of the track displacement along the principal axis of all positions.

    Args:
        ids: Vehicle id per row.
        x: Easting or local x per row [m].
        y: Northing or local y per row [m].

    Returns:
        Float Series aligned with ``ids``; tracks without displacement get +1. The axis sign is that of the SVD
        (arbitrary), so +1 is not tied to a compass direction.
    """
    xy = np.column_stack([x, y])
    axis = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)[2][0]
    s = pd.Series(xy @ axis, index=ids.index)
    disp = s.groupby(ids).agg(lambda v: v.iloc[-1] - v.iloc[0])
    return ids.map(np.sign(disp).replace(0, 1)).astype(float)


def _planar_frame(
    df: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    source: str,
    crs: str | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> gpd.GeoDataFrame:
    """Build the planar output frame of a reader.

    Adds ``orientation`` (``_orientation``) and the point geometry ``(x, y)``, sorts by ``id`` and ``datum``.

    Args:
        df: Rows with ``id`` and ``datum`` (not modified).
        x: Easting or local x per row [m].
        y: Northing or local y per row [m].
        source: Dataset name stored in ``attrs["source"]``.
        crs: CRS of the geometry, e.g. ``"EPSG:32632"``; None for local coordinates.
        attrs: Further ``attrs`` of the dataset (e.g. ``frame_rate``), added after ``coordinates`` and ``source``.

    Returns:
        GeoDataFrame with a fresh index and ``attrs`` ``coordinates = "planar"``, ``source`` and ``attrs``.
    """
    df = df.copy()
    df[C.ORIENTATION] = _orientation(df[C.ID], x, y).to_numpy()
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(x, y), crs=crs)
    gdf = gdf.sort_values([C.ID, C.TIME]).reset_index(drop=True)
    gdf.attrs.update({"coordinates": "planar", "source": source, **(attrs or {})})
    return gdf


def reference_line(gdf: gpd.GeoDataFrame, direction: int, rms_tolerance_m: float = 0.75) -> LineString | None:
    """Return the reference line of one driving direction of a planar dataset.

    The line comes from ``processing.reference_line.reference_line.estimate_ref_lines`` (binned median of the longest
    tracks, smoothing spline); it is computed for both directions and the one of ``direction`` is returned.

    Args:
        gdf: Planar reader output with ``geometry``, ``orientation`` and ``id``.
        direction: ``orientation`` of the wanted direction: > 0 for +1, otherwise -1.
        rms_tolerance_m: Allowed RMS deviation of the spline from the bin medians [m].

    Returns:
        The reference line in the coordinates of ``gdf``, oriented in the direction of travel, or None if the
        direction has no data.
    """
    from trajlab.processing.reference_line.reference_line import estimate_ref_lines

    refs = estimate_ref_lines(gdf, rms_tolerance_m=rms_tolerance_m)
    return refs[0] if direction > 0 else refs[1]
