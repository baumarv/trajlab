# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Project trajectories onto the reference line (Frenet frame).

After ``project_onto_centerline``, ``pos_lon`` [m] increases in the direction of travel and ``pos_lat`` [m] is
positive to the left of it, whichever way the reference line was digitised; ``check_pos_lon_increasing`` guards this
convention in the later steps. The alignment of the lateral axis to the road edge (``align_to_lower_bound``) is in
``trajlab.processing.alignment.road_edge``.
"""

from __future__ import annotations

import logging

import numpy as np
import geopandas as gpd
import shapely
from shapely.geometry import LineString

from trajlab import conventions as C
from trajlab.typing import TrackFrame
from trajlab.processing._common import require_columns
from trajlab.processing.alignment.road_edge import EPS, align_to_lower_bound  # noqa: F401 - the old module path

logger = logging.getLogger(__name__)

#: Vehicles whose net longitudinal displacement is below this (m) carry no
#: information about the travel direction and are ignored when it is decided.
MIN_DIRECTION_DISPLACEMENT_M = 1.0


def travel_direction_share(
    df: TrackFrame,
    lon_col: str = C.POS_LON,
    id_col: str = C.ID,
    time_col: str = C.TIME,
) -> tuple[float, int]:
    """Measure how consistently the vehicles move along the longitudinal axis.

    Args:
        df: Trajectory points with an ID, a time and a longitudinal column.
        lon_col: Column of the longitudinal position [m].
        id_col: Column of the vehicle ID.
        time_col: Column of the time.

    Returns:
        ``(share_increasing, n_moving)``: the share of moving vehicles (net displacement of at least
        ``MIN_DIRECTION_DISPLACEMENT_M``) whose ``lon_col`` increases over time, and the number of moving vehicles.
        ``share_increasing`` is NaN (and ``n_moving`` 0) when no vehicle moves or a column is missing.
    """
    if df.empty or id_col not in df.columns or time_col not in df.columns:
        return np.nan, 0
    ordered = df[[id_col, time_col, lon_col]].sort_values([id_col, time_col])
    grouped = ordered.groupby(id_col)[lon_col]
    displacement = grouped.last() - grouped.first()
    moving = displacement[displacement.abs() >= MIN_DIRECTION_DISPLACEMENT_M]
    if moving.empty:
        return np.nan, 0
    return float((moving > 0).mean()), int(len(moving))


def check_pos_lon_increasing(
    df: TrackFrame,
    step: str,
    direction_consistency_min: float = 0.9,
    lon_col: str = C.POS_LON,
    time_col: str = C.TIME,
) -> None:
    """Raise if ``pos_lon`` does not increase in the direction of travel.

    Steps 3-6 rely on this convention, which Step 1 establishes. Input that
    skips Step 1 (pre-computed ``pos_lon``) has to follow it as well.

    Args:
        df: Trajectory points with ``id``, the time and the longitudinal column.
        step: Name of the calling step, used in the error message.
        direction_consistency_min: Minimum share (0-1) of moving vehicles whose ``pos_lon`` must increase.
        lon_col: Column of the longitudinal position [m].
        time_col: Column of the time.

    Raises:
        ValueError: If fewer than ``direction_consistency_min`` of the moving vehicles have an increasing
            ``pos_lon``.
    """
    share, n_moving = travel_direction_share(df, lon_col=lon_col, time_col=time_col)
    if n_moving and share < direction_consistency_min:
        raise ValueError(
            f"{step}: pos_lon must increase in the direction of travel, but it does so for only "
            f"{share:.0%} of {n_moving} moving vehicles. Project with project_onto_centerline "
            f"(which normalises the direction) and process one travel direction per call."
        )


def project_onto_centerline(
    gdf: gpd.GeoDataFrame,
    ref_line: LineString,
    direction_consistency_min: float = 0.9,
) -> gpd.GeoDataFrame:
    """Project UTM trajectory points onto a reference line in Frenet coordinates.

    Computes the longitudinal position ``pos_lon`` (arc-length distance along
    the centerline) and the signed lateral offset ``pos_lat`` (perpendicular
    distance) for every trajectory point, then normalises both to the
    direction of travel:

    * The sign of the raw lateral offset comes from the cross product of the
      local tangent and the point-to-projection offset, i.e. it is relative
      to the digitising direction of ``ref_line``.
    * The per-vehicle net displacement along the line decides the travel
      direction. If the moving vehicles travel against the digitising
      direction, ``pos_lon <- L - pos_lon`` and ``pos_lat <- -pos_lat`` with
      ``L = ref_line.length``, which is the same as reversing the line.

    Afterwards ``pos_lon`` increases in the direction of travel and
    ``pos_lat > 0`` is left of it, whichever way the line was drawn.

    Args:
        gdf: Points with a ``geometry`` column of UTM point coordinates (e.g. EPSG:25832) and, for the direction
            check, ``id`` and ``datum``. Other columns are preserved.
        ref_line: Shapely ``LineString`` along the road, in the same CRS as ``gdf``; it may be digitised in either
            direction.
        direction_consistency_min: Minimum share (0-1) of moving vehicles that must travel in the same direction
            along the line.

    Returns:
        A copy of ``gdf`` with the added columns ``pos_lon`` (distance along the line in the direction of travel
        [m]), ``pos_lat`` (signed lateral offset [m], positive to the left of the direction of travel),
        ``pos_lon_ref`` (distance from the start of ``ref_line`` as digitised [m], for mapping results back to the
        line) and ``ref_line_reversed`` (bool: the travel direction is opposite to the digitising direction).

    Raises:
        ValueError: If the vehicles do not share one travel direction; the input then has to be split by direction.
    """
    df = gdf.copy()
    traj_points = df.geometry.values

    # Longitudinal coordinate (s) - distance along the line
    dists_along_line = shapely.line_locate_point(ref_line, traj_points)

    # Lateral coordinate (y) - signed perpendicular distance
    abs_distances = shapely.distance(traj_points, ref_line)
    proj_pts = shapely.line_interpolate_point(ref_line, dists_along_line)

    # Tangent calculation
    pts_ahead = shapely.line_interpolate_point(ref_line, dists_along_line + 0.5)
    pts_behind = shapely.line_interpolate_point(ref_line, dists_along_line - 0.5)

    dx_line = shapely.get_x(pts_ahead) - shapely.get_x(pts_behind)
    dy_line = shapely.get_y(pts_ahead) - shapely.get_y(pts_behind)

    dx_pt = shapely.get_x(traj_points) - shapely.get_x(proj_pts)
    dy_pt = shapely.get_y(traj_points) - shapely.get_y(proj_pts)

    cross_product = (dx_line * dy_pt) - (dy_line * dx_pt)
    signs = np.sign(cross_product)
    signs[signs == 0] = 1
    lat_along_line = abs_distances * signs

    df[C.POS_LON] = dists_along_line
    share, n_moving = travel_direction_share(df)
    reversed_line = False
    if n_moving:
        consistency = max(share, 1.0 - share)
        if consistency < direction_consistency_min:
            raise ValueError(
                f"Vehicles travel in both directions along the reference line ({share:.0%} of "
                f"{n_moving} moving vehicles in the digitising direction, {1 - share:.0%} against it). "
                f"Split the input by travel direction and project each direction separately."
            )
        reversed_line = share < 0.5

    if reversed_line:
        df[C.POS_LON] = ref_line.length - dists_along_line
        df[C.POS_LAT] = -lat_along_line
    else:
        df[C.POS_LAT] = lat_along_line
    df[C.POS_LON_REF] = dists_along_line
    df[C.REF_LINE_REVERSED] = reversed_line
    return df


def project_to_reference_line(
    tracks: gpd.GeoDataFrame,
    ref_line: LineString,
    *,
    direction_consistency_min: float = 0.9,
    end_margin_m: float = 1.0,
) -> TrackFrame:
    """Project the trajectory points onto the reference line and drop the points near its ends.

    Entry function of page 01 of the pipeline steps 01-10 (``docs/pipeline/01_reference_line_projection.md``).
    Requires the column ``geometry`` (UTM points; ``id`` and ``datum`` for the direction check) and adds
    ``pos_lon`` [m] (along the direction of travel), ``pos_lat`` [m] (positive to the left), ``pos_lon_ref`` [m] and
    ``ref_line_reversed`` [bool]. Method: projection onto the arc length of the line (Frenet frame), see
    ``project_onto_centerline``.

    Example:
        >>> import trajlab
        >>> from trajlab.processing.reference_line import project_to_reference_line
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = project_to_reference_line(raw[raw["orientation"] > 0], ref_east)

    Args:
        tracks: Trajectory points (a GeoDataFrame in the CRS of ``ref_line``). Not modified.
        ref_line: Reference line along the road; it may be digitised in either direction.
        direction_consistency_min: Minimum share (0-1) of moving vehicles that must travel in the same direction.
            Defaults to 0.9 (preset ``drone_hgv_paper``, ``projection.direction_consistency_min``).
        end_margin_m: Points closer than this to either end of the line [m] are dropped. Defaults to 1.0.

    Returns:
        The projected points within the line, a new frame.
    """
    require_columns(tracks, (C.GEOMETRY,), "project_to_reference_line")
    # 1. Frenet coordinates, normalised to the direction of travel
    projected = project_onto_centerline(tracks, ref_line, direction_consistency_min=direction_consistency_min)
    # 2. clamp both ends of the line; pos_lon runs from 0 to L in the direction of travel, so this is symmetric
    #    whichever way the line was digitised
    inside = (projected[C.POS_LON] > end_margin_m) & (projected[C.POS_LON] < ref_line.length - end_margin_m)
    return projected[inside].copy()
