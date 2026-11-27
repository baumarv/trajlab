# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Tests of the orchestrator: step order, skip/require rules, statistics, rounding."""

import numpy as np
import pandas as pd
import pytest

import trajlab
from trajlab.processing.pipeline import PIPELINE_STEPS, PipelineContext, PipelineStep, run_steps
from tests.conftest import run_pipeline_quietly


def test_step_order():
    """The steps run in the documented order."""
    assert [s.name for s in PIPELINE_STEPS] == [
        "projection",
        "perspective",
        "alignment",
        "stitching",
        "imputation",
        "kinematics",
        "lanes",
        "lane_correction",
        "resampling",
        "surroundings",
        "platoon_consistency",
        "lane_change_events",
    ]


def _step(name, requires=(), produces=(), enabled=True, calls=None):
    def run(df, config, context):
        calls.append(name)
        return df.assign(**{col: 1.0 for col in produces})

    return PipelineStep(name=name, requires=requires, produces=produces, enabled=lambda cfg: enabled, run=run)


def test_run_steps_skip_disable_and_stats():
    """Disabled steps are bypassed, finished steps skipped, and every step is recorded."""
    calls = []
    steps = (
        _step("off", produces=("a",), enabled=False, calls=calls),
        _step("done", produces=("x",), calls=calls),
        _step("always", produces=(), calls=calls),
        _step("new", requires=("x",), produces=("y",), calls=calls),
    )
    df = pd.DataFrame({"id": [1, 1, 2], "x": [0.0, 1.0, 2.0]})
    context = PipelineContext()
    out = run_steps(df, trajlab.PipelineConfig(), context, steps=steps)
    assert calls == ["always", "new"]
    assert "y" in out.columns
    assert [(s["step"], s["status"]) for s in context.step_stats] == [
        ("off", "disabled"),
        ("done", "skipped"),
        ("always", "ran"),
        ("new", "ran"),
    ]
    assert context.step_stats[-1]["vehicles_in"] == 2 and context.step_stats[-1]["rows_out"] == 3

    calls.clear()
    run_steps(df, trajlab.PipelineConfig(), PipelineContext(), steps=steps, force_recalculate=True)
    assert calls == ["done", "always", "new"]


def test_run_steps_missing_requirement_raises():
    """A step that runs without one of its required columns names the step and the column."""
    steps = (_step("needs_lane", requires=("lane",), produces=("z",), calls=[]),)
    with pytest.raises(ValueError, match=r"needs_lane.*'lane'"):
        run_steps(pd.DataFrame({"id": [1]}), trajlab.PipelineConfig(), PipelineContext(), steps=steps)


def test_pipeline_missing_lane_raises(synthetic):
    """Lane correction without a lane column (lane step disabled) raises a clear error."""
    config = trajlab.PipelineConfig(enable_lanes=False, enable_surroundings=False)
    with pytest.raises(ValueError, match="lane_correction"):
        run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, config)


def test_round_decimals_none_keeps_precision(synthetic):
    """round_decimals=None leaves float columns unrounded; the default rounds to 2 decimals."""
    flags = dict(enable_lanes=False, enable_lane_correction=False, enable_surroundings=False)
    raw = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, trajlab.PipelineConfig(**flags, round_decimals=None))
    rounded = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, trajlab.PipelineConfig(**flags))
    assert not np.allclose(raw["pos_lat_raw"], raw["pos_lat_raw"].round(2))
    np.testing.assert_allclose(rounded["pos_lat_raw"], raw["pos_lat_raw"].round(2))


def test_detailed_result_keeps_the_data_after_every_step(synthetic):
    """``keep_intermediates=True`` keeps a copy of the data after every step that ran."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = trajlab.run_pipeline_detailed(
            synthetic.gdf, synthetic.ref_line, trajlab.PipelineConfig(), keep_intermediates=True
        )
        lean = trajlab.run_pipeline_detailed(synthetic.gdf, synthetic.ref_line)
    inter = result.intermediates
    assert {"projection", "alignment", "kinematics", "lanes", "lane_correction", "resampling"} <= set(inter)
    assert "pos_lat_raw" not in inter["projection"].columns and "pos_lat_raw" in inter["alignment"].columns
    assert "lane" in inter["lanes"].columns and "lane_fixed" not in inter["lanes"].columns
    assert lean.intermediates == {} and len(lean.tracks) == len(result.tracks) and len(result.events)


def test_old_call_forms_return_the_old_structures(synthetic):
    """The signature before ``cache`` (``return_events``, ``return_intermediates``, positional options) still works."""
    import warnings

    gdf, ref = synthetic.gdf, synthetic.ref_line
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = trajlab.run_pipeline_detailed(gdf, ref, keep_intermediates=True)
        out, events, inter = trajlab.run_pipeline(gdf, ref, None, return_events=True, return_intermediates=True)
        only, inter2 = trajlab.run_pipeline(gdf, ref, return_intermediates=True)
        out3, events3 = trajlab.run_pipeline(gdf, ref, None, True, None, True)
        out4 = trajlab.run_pipeline(gdf, ref, None, force_recalculate=False)
    for frame in (out, only, out3, out4):
        pd.testing.assert_frame_equal(frame, new.tracks, check_exact=True)
    for table in (events, events3):
        pd.testing.assert_frame_equal(table, new.events, check_exact=True)
    assert set(inter) == set(inter2) == set(new.intermediates)


def test_unknown_cache_mode_is_rejected(synthetic):
    with pytest.raises(ValueError, match="cache must be"):
        trajlab.run_pipeline(synthetic.gdf, synthetic.ref_line, cache="force")
