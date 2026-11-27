# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The synthetic battery (M3.2): scenario design and truth labels."""

import numpy as np
import pandas as pd
import pytest

from trajlab.analysis.quality import synthetic_battery as sb
from trajlab.io.synthetic import T0, Excursion, Vehicle, lane_center, min_same_lane_gap


@pytest.mark.parametrize("family", sorted(sb.FAMILIES))
def test_families_are_collision_free_and_deterministic(family):
    scenario, _ = sb.FAMILIES[family](10.0, 0.05, 3)
    assert min_same_lane_gap(scenario.truth["lanes"]) >= 15.0
    assert sb.truth_overtakings(scenario)["events"] == 0
    again, _ = sb.FAMILIES[family](10.0, 0.05, 3)
    np.testing.assert_array_equal(scenario.gdf.geometry.x.to_numpy(), again.gdf.geometry.x.to_numpy())


def test_excursion_keeps_the_true_lane():
    veh = Vehicle(id=1, lane=1, x0=0.0, speed=25.0, excursions=[Excursion(amplitude=2.2, t_start=5.0, duration=3.0)])
    t = np.arange(0.0, 10.0, 0.1)
    assert veh.y(t).max() == pytest.approx(lane_center(1) + 2.2, abs=1e-3)  # past the boundary at 1.875 m
    assert (veh.true_lane(t) == 1).all()


def test_truth_labels_on_output_rows():
    scenario, _ = sb.family_lane_changes(10.0, 0.0, 0)
    veh = next(v for v in scenario.vehicles if v.id == 1)
    t = np.array([0.0, veh.lane_change.t_cross - 0.1, veh.lane_change.t_cross + 0.1])
    out = pd.DataFrame({"id": 1, "datum": T0 + pd.to_timedelta(t, unit="s")})
    labels = sb.truth_labels(out, scenario)["lane_gt"].tolist()
    assert labels == [veh.lane, veh.lane, veh.lane_change.target_lane]
