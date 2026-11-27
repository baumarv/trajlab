# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of step 03 runs without a configuration."""

import pytest

from trajlab.processing.alignment import AlignmentParams, align_lateral_positions
from trajlab.processing.reference_line import project_to_reference_line
from trajlab.road_layout import LaneLayout


def test_align_lateral_positions_without_config(synthetic):
    tracks = project_to_reference_line(synthetic.gdf, synthetic.ref_line)
    result = align_lateral_positions(tracks, params=AlignmentParams(target_offset_m=1.5), layout=LaneLayout(3))
    out = result.tracks
    assert {"pos_lat_raw", "y_correction"} <= set(out.columns)
    assert (out["pos_lat_raw"] == tracks["pos_lat"].to_numpy()).all()
    assert len(result.edge_profile) > 0
    assert "pos_lat_raw" not in tracks.columns  # the input is not modified


def test_align_lateral_positions_names_the_step_that_adds_a_missing_column(synthetic):
    with pytest.raises(ValueError, match="requires columns `pos_lon`, `pos_lat` - run `project_to_reference_line`"):
        align_lateral_positions(synthetic.gdf)
