# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Tie rule for exactly side-by-side neighbours."""

import numpy as np
import pandas as pd
import pytest

import trajlab

TOL = 1e-3  # default surroundings.tie_tolerance_m


def _pair(dx: float) -> pd.DataFrame:
    """Ego (id 1, lane 1, x = 100 m) and a lane-2 vehicle (id 2) at x = 100 m + dx, one instant."""
    t = pd.Timestamp("2024-01-01 08:00:00")
    return pd.DataFrame(
        {
            "id": [1, 2],
            "datum": [t, t],
            "lane": [1, 2],
            "pos_lon": [100.0, 100.0 + dx],
            "speed": [90.0, 95.0],
            "length": [4.5, 4.5],
        }
    )


@pytest.mark.parametrize("dx", [0.0, 0.5 * TOL, -0.5 * TOL, -2 * TOL])
def test_side_by_side_neighbour_is_rear(dx):
    """Within the tolerance (and behind) the adjacent vehicle is a rear neighbour with negative clearance."""
    out = trajlab.compute_surroundings(_pair(dx)).set_index("id")
    ego = out.loc[1]
    assert np.isnan(ego["id_front_left"])
    assert ego["id_rear_left"] == 2
    assert ego["clearance_rear_left"] < 0
    assert ego["headway_rear_left"] == pytest.approx(-dx)


def test_neighbour_beyond_tolerance_is_front():
    """More than the tolerance ahead, the adjacent vehicle is a front neighbour."""
    out = trajlab.compute_surroundings(_pair(2 * TOL)).set_index("id")
    ego = out.loc[1]
    assert ego["id_front_left"] == 2
    assert np.isnan(ego["id_rear_left"])


def test_tie_is_rear_from_both_sides():
    """Exactly level: each vehicle sees the other as its rear neighbour."""
    out = trajlab.compute_surroundings(_pair(0.0)).set_index("id")
    assert out.loc[1, "id_rear_left"] == 2 and np.isnan(out.loc[1, "id_front_left"])
    assert out.loc[2, "id_rear_right"] == 1 and np.isnan(out.loc[2, "id_front_right"])


def test_same_lane_tie_and_self_are_excluded():
    """Two vehicles at the same position in the same lane (a conflict) do not match, and nobody matches itself."""
    df = _pair(0.0).assign(lane=[1, 1])
    out = trajlab.compute_surroundings(df).set_index("id")
    assert out[["id_front", "id_rear"]].isna().all().all()


def test_tie_tolerance_is_configurable():
    """A larger tolerance turns a 1 cm lead into a rear neighbour."""
    out = trajlab.compute_surroundings(_pair(0.01), tie_tolerance_m=0.05).set_index("id")
    assert out.loc[1, "id_rear_left"] == 2
    assert trajlab.PipelineConfig().surroundings.tie_tolerance_m == TOL
