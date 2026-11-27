# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Smoke test of stitching and imputation through the pipeline on the synthetic example."""

import trajlab
from tests.conftest import run_pipeline_quietly


def test_stitching_and_imputation_pipeline(example_raw, example_ref_lines):
    """Stitching + imputation + kinematics produce Frenet tracks with speed.

    Imputation no longer computes kinematics itself (B16); speed always comes
    from Step 3, so Step 3 is enabled here.
    """
    stitching_config = trajlab.PipelineConfig(
        enable_projection=True,
        enable_alignment=True,
        enable_imputation=True,
        enable_kinematics=True,
        enable_lanes=False,
        enable_lane_correction=False,
        enable_surroundings=False,
        stitching=trajlab.StitchingConfig(enabled=True, stages=[{"max_gap_sec": 2.0}]),
    )
    out = run_pipeline_quietly(example_raw[example_raw["orientation"] > 0], example_ref_lines[0], stitching_config)
    assert len(out) > 0
    assert "pos_lon" in out.columns
    assert "speed" in out.columns
    assert "is_imputed" in out.columns


def _fragment(vid, t0, s0, v, d, n=30, cls="Car", fs=10.0):
    """Straight fragment with ``n`` samples at ``fs`` Hz, speed ``v`` (m/s), lateral position ``d``."""
    import numpy as np
    import pandas as pd

    t = np.arange(n) / fs
    datum = pd.Timestamp("2024-01-01") + pd.to_timedelta(t0 + t, unit="s")
    return pd.DataFrame({"id": vid, "datum": datum, "pos_lon": s0 + v * t, "pos_lat": d, "speed": v * 3.6,
                         "length": 4.5, "class": cls})  # fmt: skip


def test_speed_gate_leaves_tail_for_the_true_continuation():
    """A short-gap stage must not take a slower neighbour when the true head is beyond its window."""
    from dataclasses import replace

    import pandas as pd

    from trajlab.processing.stitching.cascade import StitchingStage, stitch_trajectories

    tail = _fragment(1, 0.0, 0.0, 30.0, 5.0)  # ends at t = 2.9 s, s = 87 m
    wrong = _fragment(2, 8.0, 87.0 + 30.0 * 5.1 - 15.0, 22.0, 5.3)  # slower vehicle, inside an 8 s stage
    true_head = _fragment(3, 11.9, 87.0 + 30.0 * 9.0, 30.0, 5.1)  # 9 s gap
    df = pd.concat([tail, wrong, true_head], ignore_index=True)
    stage = StitchingStage(max_gap_sec=8.0, base_x_error_m=3.0, max_accel_x=2.0, max_decel_x=2.5,
                           base_y_error_m=1.5, max_vy_m_per_s=1.2, absolute_max_lateral_m=5.0)  # fmt: skip
    loose = stitch_trajectories(df, stage)
    first_id = lambda out, frag: out.loc[out.index[df["id"] == frag], "id"].iloc[0]  # noqa: E731
    assert first_id(loose, 1) == first_id(loose, 2)  # without the gate: tail joined to the slower vehicle
    gated = stitch_trajectories(df, replace(stage, max_dv_m_per_s=3.0))
    assert gated["id"].nunique() == 3  # the slower vehicle is rejected, the tail stays free
    later = stitch_trajectories(gated, replace(stage, max_gap_sec=16.0, max_accel_x=0.5, max_decel_x=0.5,
                                               max_dv_m_per_s=3.0))  # fmt: skip
    assert later.loc[later["pos_lon"] < 50, "id"].iloc[0] == later.loc[later["pos_lon"] > 300, "id"].iloc[0]


def test_state_window_estimates_velocity_from_a_time_window():
    """``state_window_sec`` fits the slope over the window instead of the last 5 samples (robust to end jitter)."""
    import numpy as np
    import pandas as pd

    from trajlab.processing.stitching.cascade import StitchingStage, stitch_trajectories

    tail = _fragment(1, 0.0, 0.0, 30.0, 5.0)
    tail.loc[tail.index[-2:], "pos_lon"] += np.array([0.6, -0.6])  # jitter at the end: 5-point slope off by ~3 m/s
    head = _fragment(2, 8.9, 87.0 + 30.0 * 6.0, 30.0, 5.0)
    df = pd.concat([tail, head], ignore_index=True)
    stage = {"max_gap_sec": 8.0, "base_x_error_m": 3.0, "max_accel_x": 0.25, "max_decel_x": 0.25}
    assert stitch_trajectories(df, StitchingStage(**stage))["id"].nunique() == 2
    assert stitch_trajectories(df, StitchingStage(**stage, state_window_sec=1.0))["id"].nunique() == 1


def test_flat_keyword_form_gives_the_same_result_as_the_stage():
    """The former flat signature (stage parameters as keywords or positionally) still works and agrees."""
    import dataclasses
    import inspect

    import pandas as pd
    from pandas.testing import assert_frame_equal

    from trajlab.processing.stitching.cascade import StitchingStage, _stitch_trajectories_flat, stitch_trajectories

    df = pd.concat([_fragment(1, 0.0, 0.0, 30.0, 5.0), _fragment(2, 4.0, 117.0, 30.0, 5.1)], ignore_index=True)
    links_flat, links_stage = [], []
    flat = stitch_trajectories(df, max_gap_sec=2.0, state_window_sec=1.0, links_out=links_flat)
    staged = stitch_trajectories(df, StitchingStage(max_gap_sec=2.0, state_window_sec=1.0), links_out=links_stage)
    assert_frame_equal(flat, staged, check_exact=True)
    assert flat["id"].nunique() == 1 and links_flat == links_stage
    assert_frame_equal(stitch_trajectories(df, "id", 2.0), staged, check_exact=True)  # positional: id_col, max_gap
    defaults = {p.name: p.default for p in inspect.signature(_stitch_trajectories_flat).parameters.values()}
    for f in dataclasses.fields(StitchingStage):  # the flat defaults are those of the stage
        assert defaults[f.name] == f.default, f.name


def test_stitching_data_loss_check_raises_also_under_python_O():
    """The row-count check of ``stitch_trajectories`` raises explicitly (no ``assert``, so it holds under ``-O``)."""
    import subprocess
    import sys

    import pytest

    from trajlab.processing.stitching.cascade import _check_no_data_loss

    _check_no_data_loss(10, 10)
    with pytest.raises(RuntimeError, match=r"Data loss! Before: 10, After: 9"):
        _check_no_data_loss(10, 9)
    code = (
        "from trajlab.processing.stitching.cascade import _check_no_data_loss\n"
        "try:\n    _check_no_data_loss(3, 2)\nexcept RuntimeError:\n    raise SystemExit(7)\n"
    )
    r = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert r.returncode == 7, r.stderr
