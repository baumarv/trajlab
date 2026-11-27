# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry functions of step 10 and the platoon consistency run without a configuration."""

import pytest

from trajlab.processing.kinematics import reconstruct_kinematics
from trajlab.processing.kinematics.platoon import enforce_platoon_consistency
from trajlab.processing.lanes import estimate_lane_geometry
from trajlab.processing.reference_line import project_to_reference_line
from trajlab.processing.surroundings import compute_surroundings, resample_tracks


@pytest.fixture(scope="module")
def reconstructed(synthetic):
    return reconstruct_kinematics(project_to_reference_line(synthetic.gdf, synthetic.ref_line))


def test_resample_tracks_takes_the_reconstruction_grid(reconstructed):
    result = resample_tracks(reconstructed.tracks, rate_hz=10.0, mp_tracks=reconstructed.mp_tracks)
    step = result.tracks.sort_values(["id", "datum"]).groupby("id")["datum"].diff().dt.total_seconds().median()
    assert step == pytest.approx(0.1)
    assert result.rows_from_mp_grid > 0.9 * len(result.tracks)
    assert (
        resample_tracks(reconstructed.tracks, rate_hz=5.0, mp_tracks=reconstructed.mp_tracks).rows_from_mp_grid is None
    )


def test_surroundings_and_platoon_consistency_without_config(reconstructed):
    on_grid = resample_tracks(reconstructed.tracks, mp_tracks=reconstructed.mp_tracks).tracks
    with_neighbors = compute_surroundings(estimate_lane_geometry(on_grid).tracks)
    assert {"id_front", "clearance_front", "headway_rear_left"} <= set(with_neighbors.columns)
    result = enforce_platoon_consistency(with_neighbors, output_rate_hz=10.0)
    assert result.report is not None and "rows_below_h_min_after" in result.report
    assert enforce_platoon_consistency(with_neighbors, output_rate_hz=25.0).report is None


def test_resample_tracks_names_a_missing_column(reconstructed):
    with pytest.raises(ValueError, match="resample_tracks requires column `datum`"):
        resample_tracks(reconstructed.tracks.drop(columns="datum"))
