# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Extract a reference line per travel direction from the raw trajectories (ensemble average and B-spline).

The reference line defines the Frenet frame of the pipeline: ``pos_lon`` [m] along the line in the direction of
travel, ``pos_lat`` [m] to the left of it.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString
from scipy.interpolate import splprep, splev

from trajlab import conventions as C
from trajlab.typing import FloatArray


#: Backward motion (m) along the principal axis beyond which a trajectory
#: counts as "not monotonic" - the road then curves too much for one axis.
MONOTONIC_TOLERANCE_M = 5.0


def _principal_axis(xy: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the centre and the first principal direction (unit vector) of 2-D points ``xy`` (n, 2)."""
    center = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - center, full_matrices=False)
    return center, vt[0]


def estimate_ref_lines(
    gdf_raw: gpd.GeoDataFrame,
    s_step: float = 5.0,
    smoothing_factor: float | None = None,
    top_n_vehicles: int = 30,
    rms_tolerance_m: float | None = 0.75,
) -> tuple[LineString | None, LineString | None]:
    """Extract smooth reference lines per travel direction from raw trajectories (ensemble average and B-spline).

    Per travel direction (``orientation > 0`` and ``< 0``):

    1. The road axis is the first principal component of the centred UTM
       coordinates, oriented in the direction of travel (the median net
       displacement of the vehicles along it is positive). All points are
       expressed in this axis frame: ``s`` along the axis, ``n`` across it.
    2. The ``top_n_vehicles`` trajectories with the largest extent along the
       axis form the ensemble. In bins of ``s_step`` metres along the axis,
       the mean ``s`` and the median ``n`` of their points are taken; this
       cancels individual lane changes and steering wobble.
    3. A smoothing cubic B-spline is fitted through the bin values in the
       direction of travel and transformed back to UTM. Its smoothing
       condition ``s = n_bins * rms_tolerance_m**2`` lets the line deviate
       from the bin medians by at most ``rms_tolerance_m`` (RMS).

    Because the bins follow the principal axis, the road may have any
    orientation (east-west, north-south, diagonal). Limitation: roads that
    curve by more than about 60-70 degrees within the recording area are not
    supported, because the trajectories are then no longer monotonic along a
    single axis; a ``UserWarning`` is emitted when a vehicle moves backwards
    along the axis by more than 5 m. Use a user-supplied reference line (for
    example from OSM) for such sites.

    Without a time column the axis is oriented by the former convention (``orientation > 0`` towards increasing
    x). Without an orientation column (``orientation`` or ``direction``) all points form the first direction.

    Args:
        gdf_raw: Raw trajectories with point ``geometry`` (UTM [m]), ``orientation`` and ``id`` (else
            ``vehicle_id``, else the first column); ``datum`` (if present) orders each track in time for the
            direction check.
        s_step: Bin width along the axis [m].
        smoothing_factor: Deprecated B-spline smoothing multiplier (``s = smoothing_factor * number of bins``, i.e.
            an RMS tolerance of ``sqrt(smoothing_factor)`` m); overrides ``rms_tolerance_m`` with a
            ``DeprecationWarning``. The former default 100 allowed 10 m RMS.
        top_n_vehicles: Number of trajectories with the largest extent along the axis used for the ensemble.
        rms_tolerance_m: Maximum RMS deviation [m] of the line from the binned median trajectory; may be None only
            together with ``smoothing_factor``.

    Returns:
        ``(ref_line_east, ref_line_west)``: shapely ``LineString`` (2000 points, UTM) for ``orientation > 0`` and
        ``orientation < 0``, each digitised in its direction of travel; None for a direction with too little data
        (fewer than 4 bins with 3 points, or less than 10 m extent).

    Raises:
        ValueError: If ``rms_tolerance_m`` is None without ``smoothing_factor``.
    """
    if smoothing_factor is not None:
        warnings.warn(
            "estimate_ref_lines(smoothing_factor=...) is deprecated; use rms_tolerance_m (metres, RMS deviation)",
            DeprecationWarning,
            stacklevel=2,
        )
        rms_tolerance_m = float(np.sqrt(smoothing_factor))
    if rms_tolerance_m is None:
        raise ValueError("estimate_ref_lines: rms_tolerance_m may be None only together with smoothing_factor")
    tol: float = rms_tolerance_m
    df_temp = gdf_raw.copy()

    # Standardize ID column
    id_col = (
        C.ID if C.ID in df_temp.columns else ("vehicle_id" if "vehicle_id" in df_temp.columns else df_temp.columns[0])
    )
    df_temp["_id"] = df_temp[id_col]

    # Standardize Orientation column
    orient_col = (
        C.ORIENTATION if C.ORIENTATION in df_temp.columns else ("direction" if "direction" in df_temp.columns else None)
    )

    df_temp[C.UTM_X] = gdf_raw.geometry.x
    df_temp[C.UTM_Y] = gdf_raw.geometry.y

    def build_direction_ensemble_bspline(df_dir: pd.DataFrame, positive_dir: bool = True) -> LineString | None:
        """Return the reference line of one direction (steps 1-3 above), or None with too little data.

        Args:
            df_dir: Raw points of one travel direction with ``_id``, ``utm_x`` / ``utm_y`` [m] and, if present,
                ``datum``.
            positive_dir: True for ``orientation > 0``; only used for the axis orientation without a time column.

        Returns:
            The line in UTM [m], digitised in the direction of travel, or None.
        """
        if df_dir.empty or len(df_dir) < 2:
            return None
        if C.TIME in df_dir.columns:
            df_dir = df_dir.sort_values(["_id", C.TIME])
        xy = df_dir[[C.UTM_X, C.UTM_Y]].to_numpy(dtype=float)
        center, axis = _principal_axis(xy)

        # Orient the axis in the direction of travel. Without timestamps,
        # fall back to the old convention (positive orientation = increasing x).
        s = (xy - center) @ axis
        if C.TIME in df_dir.columns:
            disp = pd.Series(s, index=df_dir.index).groupby(df_dir["_id"]).agg(lambda v: v.iloc[-1] - v.iloc[0])
            flip = np.median(disp) < 0
        else:
            flip = (axis[0] < 0) == positive_dir
        if flip:
            axis = -axis
            s = -s
        normal = np.array([-axis[1], axis[0]])
        n = (xy - center) @ normal
        frame = pd.DataFrame({"_id": df_dir["_id"].to_numpy(), "s": s, "n": n})

        veh_extent = frame.groupby("_id")["s"].agg(lambda v: v.max() - v.min())
        top_ids = veh_extent.nlargest(top_n_vehicles).index
        df_top = frame[frame["_id"].isin(top_ids)]

        # Monotonicity along the axis (in time order): a strongly curved road
        # makes vehicles move "backwards" along a single axis.
        backward = df_top.groupby("_id")["s"].agg(
            lambda v: float(np.max(np.maximum.accumulate(v.to_numpy()) - v.to_numpy()))
        )
        if C.TIME in df_dir.columns and (backward > MONOTONIC_TOLERANCE_M).any():
            warnings.warn(
                f"estimate_ref_lines: {int((backward > MONOTONIC_TOLERANCE_M).sum())} of {len(backward)} trajectories "
                f"are not monotonic along the principal axis (backward motion up to {backward.max():.0f} m). The road "
                "probably curves too much for one axis; supply a reference line (e.g. from OSM) instead.",
                UserWarning,
                stacklevel=3,
            )

        min_s, max_s = df_top["s"].min(), df_top["s"].max()
        if max_s - min_s < 10.0:
            return None

        s_bins = np.arange(min_s, max_s, s_step)
        binned_s: Any  # Any: list of bin values, then the sorted array
        binned_n: Any
        binned_s, binned_n = [], []
        for i in range(len(s_bins) - 1):
            sub = df_top[(df_top["s"] >= s_bins[i]) & (df_top["s"] < s_bins[i + 1])]
            if len(sub) >= 3:
                binned_s.append(np.mean(sub["s"]))
                binned_n.append(np.median(sub["n"]))

        if len(binned_s) < 4:
            return None

        order = np.argsort(binned_s)  # direction of travel
        binned_s = np.asarray(binned_s)[order]
        binned_n = np.asarray(binned_n)[order]

        # Fit cubic B-Spline in the axis frame, then back to UTM.
        tck, _ = splprep([binned_s, binned_n], s=len(binned_s) * tol**2, k=3)
        s_sm, n_sm = splev(np.linspace(0, 1, 2000), tck)
        pts = center + np.outer(s_sm, axis) + np.outer(n_sm, normal)
        return LineString(pts)

    if orient_col and orient_col in df_temp.columns:
        df_east = df_temp[df_temp[orient_col] > 0]
        df_west = df_temp[df_temp[orient_col] < 0]
    else:
        df_east = df_temp
        df_west = pd.DataFrame()

    ref_line_east = build_direction_ensemble_bspline(df_east, positive_dir=True)
    ref_line_west = build_direction_ensemble_bspline(df_west, positive_dir=False)

    return ref_line_east, ref_line_west


extract_ref_lines = estimate_ref_lines  # alias for code that predates the rename; not public
