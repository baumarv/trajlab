# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Conflict resolution must respect lane validity."""

import pandas as pd

import trajlab

CENTERS = {0: -1.875, 1: 1.875, 2: 5.625}


def _overlap(pos_lon: float = 100.0) -> pd.DataFrame:
    """Two vehicles in lane 1 at the same instant, 2 m apart (overlapping), the first one far right."""
    t = pd.Timestamp("2024-01-01 08:00:00")
    return pd.DataFrame(
        {
            "id": [1, 2],
            "datum": [t, t],
            "pos_lon": [pos_lon, pos_lon + 2.0],
            "pos_lat": [0.5, 2.5],
            "length": [4.5, 4.5],
            "lane_fixed": [1, 1],
            "is_changing_lane": [False, False],
        }
    )


def test_conflict_outside_zone_never_produces_lane_0():
    """Next to the rightmost main lane, outside any zone, lane 0 is not a candidate."""
    out = trajlab.resolve_in_lane_conflicts(_overlap(), CENTERS)
    assert (out["lane_fixed"] != 0).all(), out[["id", "lane_fixed"]]
    assert sorted(out["lane_fixed"]) == [1, 2]


def test_conflict_inside_zone_may_use_lane_0():
    """Inside an auxiliary-lane zone lane 0 stays a candidate."""
    zone = trajlab.AuxLaneZone(50.0, 150.0, "acceleration")
    out = trajlab.resolve_in_lane_conflicts(_overlap(), CENTERS, aux_lane_zones=[zone])
    assert sorted(out["lane_fixed"]) == [0, 1]


def test_edge_snapping_outside_zone_never_produces_lane_0():
    """A lane-change flag at the start of a track snaps to the nearest valid lane, not to lane 0."""
    df = _overlap().iloc[[0]].assign(is_changing_lane=True, pos_lat=-1.0)
    out = trajlab.resolve_in_lane_conflicts(df, CENTERS)
    assert out["lane_fixed"].iloc[0] == 1


def test_conflict_with_a_single_valid_lane_is_left_alone():
    """With only lanes 0 and 1 and no zone, there is no valid pair: the lanes stay as they are."""
    out = trajlab.resolve_in_lane_conflicts(_overlap(), {0: -1.875, 1: 1.875})
    assert (out["lane_fixed"] == 1).all()
