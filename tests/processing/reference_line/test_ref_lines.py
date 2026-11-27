# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""estimate_ref_lines for arbitrary road orientations."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely

import trajlab
from tests.synthetic import ORIGIN, Vehicle, lane_center, make_scenario

ROAD_LENGTH = 400.0


def _rotated_road(angle_deg: float) -> tuple:
    """A 3-lane road with 10 vehicles per lane, rotated by ``angle_deg`` around ORIGIN (0 = eastbound).

    Every lane carries the same number of vehicles over the full road, so
    the ensemble median of the lateral position is the centre of lane 2.

    Returns:
        ``(gdf, axis_point, axis_direction)`` with the true axis (centre of
        lane 2) as a point and a unit direction vector in UTM.
    """
    vehicles = [
        Vehicle(id=100 * lane + k, lane=lane, x0=-40.0 * k, speed=25.0) for lane in (1, 2, 3) for k in range(10)
    ]
    sc = make_scenario(vehicles, road_length=ROAD_LENGTH, duration_s=32.0, truth_times=np.array([0.0]))
    theta = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy = np.column_stack([sc.gdf.geometry.x - ORIGIN[0], sc.gdf.geometry.y - ORIGIN[1]]) @ rot.T
    gdf = sc.gdf.copy()
    gdf = gpd.GeoDataFrame(
        gdf.drop(columns="geometry"),
        geometry=gpd.points_from_xy(xy[:, 0] + ORIGIN[0], xy[:, 1] + ORIGIN[1]),
        crs=sc.gdf.crs,
    )
    direction = rot @ np.array([1.0, 0.0])
    axis_point = np.array(ORIGIN) + rot @ np.array([0.0, lane_center(2)])
    return gdf, axis_point, direction


def _max_distance_to_axis(line, axis_point, direction, trim_m: float = 20.0) -> float:
    pts = np.array(line.coords)
    along = (pts - axis_point) @ direction
    inner = (along > trim_m) & (along < ROAD_LENGTH - trim_m)
    normal = np.array([-direction[1], direction[0]])
    return float(np.abs((pts[inner] - axis_point) @ normal).max())


@pytest.mark.parametrize("angle_deg", [0.0, 90.0, 45.0, 180.0 + 45.0])
def test_reference_line_follows_any_orientation(angle_deg):
    """East-west, north-south and diagonal roads give a reference line within 0.2 m of the true axis."""
    gdf, axis_point, direction = _rotated_road(angle_deg)
    ref, _ = trajlab.estimate_ref_lines(gdf)
    assert ref is not None
    assert _max_distance_to_axis(ref, axis_point, direction) <= 0.2
    # Digitised in the direction of travel.
    start, end = np.array(ref.coords[0]), np.array(ref.coords[-1])
    assert (end - start) @ direction > 0.9 * ROAD_LENGTH


def test_strongly_curved_road_warns():
    """Trajectories that are not monotonic along the principal axis trigger a warning."""
    gdf, _, _ = _rotated_road(0.0)
    # Bend the road through 270 degrees (radius 60 m): no single axis is monotonic.
    x = gdf.geometry.x - ORIGIN[0]
    y = gdf.geometry.y - ORIGIN[1]
    phi = 1.5 * np.pi * x / ROAD_LENGTH
    r = 60.0 + y
    bent = gpd.GeoDataFrame(
        gdf.drop(columns="geometry"),
        geometry=gpd.points_from_xy(ORIGIN[0] + r * np.sin(phi), ORIGIN[1] - r * np.cos(phi)),
        crs=gdf.crs,
    )
    with pytest.warns(UserWarning, match="principal axis"):
        trajlab.estimate_ref_lines(bent)


def test_example_reference_lines_still_valid(example_raw):
    """The synthetic example still yields both reference lines, close to the trajectories."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        east, west = trajlab.estimate_ref_lines(example_raw)
    for line, sign in ((east, 1), (west, -1)):
        pts = example_raw[example_raw["orientation"] * sign > 0].geometry.values
        assert float(np.median(shapely.distance(pts, line))) < 10.0


def test_rms_tolerance_none_needs_smoothing_factor():
    """``rms_tolerance_m=None`` without ``smoothing_factor`` raises a clear ValueError up front."""
    gdf, _, _ = _rotated_road(0.0)
    with pytest.raises(ValueError, match="rms_tolerance_m may be None only"):
        trajlab.estimate_ref_lines(gdf, rms_tolerance_m=None)
    with pytest.warns(DeprecationWarning):
        east, _ = trajlab.estimate_ref_lines(gdf, smoothing_factor=0.5625, rms_tolerance_m=None)
    assert east is not None
