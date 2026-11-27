# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of step 06 runs without a configuration."""

import pytest

from trajlab.processing.alignment import align_lateral_positions
from trajlab.processing.lanes import LaneGeometryParams, estimate_lane_geometry
from trajlab.processing.reference_line import project_to_reference_line
from trajlab.road_layout import LaneLayout


def test_estimate_lane_geometry_without_config(synthetic):
    tracks = align_lateral_positions(project_to_reference_line(synthetic.gdf, synthetic.ref_line)).tracks
    result = estimate_lane_geometry(tracks, params=LaneGeometryParams(gmm_model="free"), layout=LaneLayout(3))
    assert set(result.tracks["lane"].unique()) <= {-1, 0, 1, 2, 3}
    assert (result.tracks["lane"] >= 1).mean() > 0.9
    assert {"km_bin", "lane", "center_y"} <= set(result.centers.columns)
    assert result.diagnostics["gmm_model"] == "free"
    assert "lane" not in tracks.columns


def test_estimate_lane_geometry_names_a_missing_column(synthetic):
    with pytest.raises(ValueError, match="estimate_lane_geometry requires columns"):
        estimate_lane_geometry(synthetic.gdf)
