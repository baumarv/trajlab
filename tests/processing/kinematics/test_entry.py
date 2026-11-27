# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of step 05 runs without a configuration, on a DataFrame without geometry as well."""

import pandas as pd
import pytest

from trajlab.processing.kinematics import KinematicsParams, reconstruct_kinematics
from trajlab.processing.reference_line import project_to_reference_line


@pytest.fixture(scope="module")
def projected(synthetic):
    return project_to_reference_line(synthetic.gdf, synthetic.ref_line)


def test_reconstruct_kinematics_without_config(projected):
    result = reconstruct_kinematics(projected)
    out = result.tracks
    assert {"speed", "acceleration", "mp_reconstructed"} <= set(out.columns)
    assert out["speed"].between(50, 200).all()  # km/h on the synthetic motorway
    assert set(result.mp_tracks) <= set(out["id"]) and result.counters["vehicles"] == len(result.mp_tracks)
    assert "trim_track_ends" in result.counters  # the preset cuts the track ends


def test_reconstruct_kinematics_savgol_on_a_plain_dataframe(projected):
    plain = pd.DataFrame(projected.drop(columns="geometry"))
    out = reconstruct_kinematics(plain, params=KinematicsParams(method="savgol")).tracks
    assert type(out) is pd.DataFrame and "speed" in out.columns


def test_reconstruct_kinematics_names_the_step_that_adds_a_missing_column(synthetic):
    with pytest.raises(ValueError, match="run `project_to_reference_line` first"):
        reconstruct_kinematics(synthetic.gdf)
