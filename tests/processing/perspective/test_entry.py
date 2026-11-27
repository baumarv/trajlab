# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of step 02 runs without a configuration; its default diagnostic pass equals the pipeline's."""

import numpy as np
import pytest

import trajlab
from tests.processing.perspective.test_perspective import _scenario
from trajlab.processing.perspective import PerspectiveParams, correct_perspective
from trajlab.processing.pipeline import PipelineContext, run_steps
from trajlab.processing.reference_line import project_to_reference_line


@pytest.fixture(scope="module")
def scenario():
    return _scenario()


@pytest.fixture(scope="module")
def projected(scenario):
    return project_to_reference_line(scenario.gdf, scenario.ref_line)


def test_correct_perspective_without_config(projected):
    result = correct_perspective(projected, params=PerspectiveParams(correction="class_offset_empirical"))
    assert result.estimate["applied"] and result.estimate["source"] == "estimated"
    hgv = (projected["class"] == "Heavy Vehicle").to_numpy()
    shift = projected["pos_lat"].to_numpy() - result.tracks["pos_lat"].to_numpy()
    assert np.allclose(shift[~hgv], 0.0) and abs(shift[hgv].mean()) > 0.5
    assert "lane" not in result.tracks.columns  # the diagnostic passes work on copies


def test_default_diagnostic_pass_equals_the_pipeline(scenario, projected):
    """Standalone (entry functions chained) and in the pipeline (run_steps) the estimate is the same."""
    standalone = correct_perspective(projected, params=PerspectiveParams(correction="constant_class_offset"))
    config = trajlab.PipelineConfig(
        perspective=trajlab.PerspectiveConfig(correction="constant_class_offset"),
        stitching=trajlab.StitchingConfig(enabled=False),
        kinematics=trajlab.KinematicsConfig(enabled=False),
        lanes=trajlab.LanesConfig(enabled=False),
        lane_change=trajlab.LaneChangeConfig(enabled=False),
        resampling=trajlab.ResamplingConfig(rate_hz=None),
        surroundings=trajlab.SurroundingsConfig(enabled=False),
    )
    context = PipelineContext(ref_line=scenario.ref_line)
    piped = run_steps(projected.copy(), config, context)
    assert context.artifacts["perspective"] == standalone.estimate
    # the pipeline aligns after the correction; pos_lat_raw is the corrected position before the alignment
    np.testing.assert_array_equal(piped["pos_lat_raw"].to_numpy(), standalone.tracks["pos_lat"].to_numpy())


def test_correct_perspective_names_a_missing_column(projected):
    with pytest.raises(ValueError, match="correct_perspective requires column `pos_lat`"):
        correct_perspective(projected.drop(columns="pos_lat"))
