# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of steps 08 and 09 runs without a configuration, with both methods."""

import pytest

from trajlab.processing.alignment import align_lateral_positions
from trajlab.processing.kinematics import reconstruct_kinematics
from trajlab.processing.lanes import LaneAssignmentParams, assign_lanes, estimate_lane_geometry
from trajlab.processing.reference_line import project_to_reference_line


@pytest.fixture(scope="module")
def labeled(synthetic):
    tracks = align_lateral_positions(project_to_reference_line(synthetic.gdf, synthetic.ref_line)).tracks
    return estimate_lane_geometry(reconstruct_kinematics(tracks).tracks).tracks


@pytest.mark.parametrize("method", ["hmm", "heuristic"])
def test_assign_lanes_without_config(labeled, synthetic, method):
    result = assign_lanes(labeled, params=LaneAssignmentParams(method=method), road_length_m=synthetic.ref_line.length)
    assert {"lane_fixed", "is_changing_lane", "is_lateral_excursion"} <= set(result.tracks.columns)
    assert (result.tracks["lane"] == result.tracks["lane_fixed"]).all()
    changes = result.events[result.events["event_type"] == "lane_change"]
    assert len(changes) == 2 and "near_road_end" in result.events.columns
    assert (result.hmm_geometry is not None) == (method == "hmm")


def test_assign_lanes_names_the_step_that_adds_a_missing_column(labeled):
    with pytest.raises(ValueError, match="assign_lanes requires column `speed` - run `reconstruct_kinematics` first"):
        assign_lanes(labeled.drop(columns="speed"))
