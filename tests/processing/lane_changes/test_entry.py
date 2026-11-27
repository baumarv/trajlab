# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of step 07 runs without a configuration."""

import pytest

from trajlab.processing.lane_changes import LaneChangeParams, detect_lane_changes


def test_detect_lane_changes_without_config(synthetic_out):
    defaults = LaneChangeParams()
    events = detect_lane_changes(synthetic_out, lat_speed_threshold_mps=defaults.lat_speed_threshold_mps)
    assert len(events) == 2  # the scenario has two lane changes
    assert set(events["lc_direction"]) <= {-1, 1}


def test_detect_lane_changes_names_the_step_that_adds_a_missing_column(synthetic_out):
    with pytest.raises(ValueError, match="detect_lane_changes requires column `lane` - run `estimate_lane_geometry`"):
        detect_lane_changes(synthetic_out.drop(columns="lane"))
