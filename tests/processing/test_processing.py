# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step-by-step smoke tests of the processing functions on the synthetic example."""

import numpy as np
import pandas as pd
import geopandas as gpd
import pytest

import trajlab
from tests.conftest import run_pipeline_quietly


@pytest.fixture(scope="module")
def east_steps(example_raw, example_ref_lines):
    """Runs Steps 1-6 one function at a time on the eastbound direction of the synthetic example.

    Returns:
        Dict with the intermediate result of every step.
    """
    ref_line_east = example_ref_lines[0]
    gdf_east_raw = example_raw[example_raw["orientation"] > 0].copy()
    config = trajlab.PipelineConfig()
    steps = {}

    gdf_proj = trajlab.processing.project_onto_centerline(gdf_east_raw, ref_line_east)
    steps["projected"] = gdf_proj[
        (gdf_proj["pos_lon"] > 1.0) & (gdf_proj["pos_lon"] < ref_line_east.length - 1.0)
    ].copy()

    steps["aligned"], _ = trajlab.processing.align_to_lower_bound(
        steps["projected"], km_step=10.0, smoothing_sigma_m=30.0
    )

    smoothed_dfs = []
    for _, df_v in steps["aligned"].groupby("id"):
        df_v = df_v.sort_values("datum").copy()
        pos = df_v["pos_lon"].values
        if len(pos) >= 2 and np.max(np.maximum.accumulate(pos) - pos) > config.kinematics.max_reversal_m:
            continue
        lon_s, lat_s, speed_s, acc_s = trajlab.processing.apply_kinematic_smoothing(
            x_pos=df_v["pos_lon"].values,
            y_pos=df_v["pos_lat"].values,
            timestamps=df_v["datum"].values,
            smooth_window_frames=config.get_smooth_window_frames(30.0),
            poly_order=config.kinematics.poly_order,
        )
        df_v["pos_lon"], df_v["pos_lat"], df_v["speed"], df_v["acceleration"] = lon_s, lat_s, speed_s, acc_s
        smoothed_dfs.append(df_v)
    steps["smoothed"] = gpd.GeoDataFrame(
        pd.concat(smoothed_dfs, ignore_index=True), geometry="geometry", crs=steps["aligned"].crs
    )

    df_labeled, _, _ = trajlab.processing.estimate_lanes_rolling_tracker(
        steps["smoothed"],
        lon_step=config.lanes.lon_step_m,
        window_size=config.lanes.window_size_m,
        max_lanes=config.lanes.n_main_lanes,
        max_drift=config.lanes.max_drift_m,
    )
    steps["lanes"] = trajlab.processing.collapse_and_standardize_lanes(df_labeled, max_lanes=config.lanes.n_main_lanes)

    corrected, _, lane_centers = trajlab.processing.apply_lane_correction(steps["lanes"])
    steps["resolved"] = trajlab.processing.resolve_in_lane_conflicts(corrected, lane_centers)

    resolved = steps["resolved"].copy()
    resolved["lane"] = resolved["lane_fixed"]
    steps["final"] = trajlab.processing.compute_surroundings(resolved, v_col="speed")
    return steps


def test_projection(east_steps):
    """Step 1 adds Frenet coordinates."""
    assert {"pos_lon", "pos_lat"} <= set(east_steps["projected"].columns)
    assert len(east_steps["projected"]) > 0


def test_alignment(east_steps):
    """Step 2 keeps the raw lateral position and the correction."""
    assert {"pos_lat_raw", "y_correction"} <= set(east_steps["aligned"].columns)


def test_kinematics(east_steps):
    """Step 3 adds speed and acceleration."""
    assert {"speed", "acceleration"} <= set(east_steps["smoothed"].columns)


def test_lane_tracking(east_steps):
    """Step 4 assigns a lane to every point."""
    lanes = east_steps["lanes"]["lane"]
    assert lanes.notna().all()
    assert lanes.nunique() <= trajlab.PipelineConfig().lanes.n_main_lanes


def test_lane_correction(east_steps):
    """Step 5 adds the corrected lane and the lane-change flag."""
    assert {"lane_fixed", "is_changing_lane"} <= set(east_steps["resolved"].columns)


def test_surroundings(east_steps):
    """Step 6 adds the six neighbour positions."""
    final = east_steps["final"]
    for pos in ("front", "rear", "front_left", "rear_left", "front_right", "rear_right"):
        assert {f"id_{pos}", f"headway_{pos}", f"clearance_{pos}", f"rel_speed_{pos}"} <= set(final.columns)


def test_step_bypass_flags(east_steps):
    """Disabled steps are skipped and add no columns."""
    bypass_config = trajlab.PipelineConfig(
        enable_projection=False,
        enable_alignment=False,
        enable_kinematics=True,
        enable_lanes=False,
        enable_lane_correction=False,
        enable_surroundings=False,
    )
    df_kin_only = run_pipeline_quietly(east_steps["projected"], config=bypass_config)
    assert "speed" in df_kin_only.columns
    assert "lane" not in df_kin_only.columns


def test_kinematic_boundary_padding():
    """Constant-speed padding keeps the smoothed speed stable at the track ends."""
    rng = np.random.RandomState(42)
    v_true = 30.0  # m/s
    t = np.arange(100) / 30.0
    x_noisy = 100.0 + v_true * t + rng.normal(0, 0.05, size=t.size)
    y_noisy = rng.normal(0, 0.02, size=t.size)
    ts = pd.date_range("2024-10-07 08:00:00", periods=100, freq="33333333ns")

    _, _, speed_kmh, acc_ms2 = trajlab.processing.apply_kinematic_smoothing(
        x_pos=x_noisy, y_pos=y_noisy, timestamps=ts, smooth_window_frames=31, poly_order=3
    )

    true_speed_kmh = v_true * 3.6
    init_speed_err = np.abs(speed_kmh[:5] - true_speed_kmh).mean()
    final_speed_err = np.abs(speed_kmh[-5:] - true_speed_kmh).mean()
    assert init_speed_err < 1.5, f"Boundary start speed error too high: {init_speed_err:.2f} km/h"
    assert final_speed_err < 1.5, f"Boundary end speed error too high: {final_speed_err:.2f} km/h"
    assert np.max(np.abs(acc_ms2)) < 3.0, f"Boundary acceleration spike detected: {np.max(np.abs(acc_ms2)):.2f} m/s²"


@pytest.mark.plots
def test_export_diagnostic_plots(east_steps):
    """Exports the diagnostic plots to tests/plots/ (opt-in: ``pytest -m plots``)."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    from tests.helpers import PLOT_DIR, generate_pipeline_test_plots

    generate_pipeline_test_plots(east_steps["final"])
    assert any(PLOT_DIR.glob("*.png"))


def test_edge_freeze_in_metres_matches_bins(east_steps):
    """``edge_freeze_m`` = 100 m equals the legacy 10 bins of 10 m; 0 disables the freeze."""
    projected = east_steps["projected"]
    by_bins, prof_bins = trajlab.processing.align_to_lower_bound(projected, edge_freeze_bins=10)
    by_m, prof_m = trajlab.processing.align_to_lower_bound(projected, edge_freeze_m=100.0)
    np.testing.assert_array_equal(by_m["pos_lat"].to_numpy(), by_bins["pos_lat"].to_numpy())
    _, prof_off = trajlab.processing.align_to_lower_bound(projected, edge_freeze_m=0.0)
    _, prof_none = trajlab.processing.align_to_lower_bound(projected, edge_freeze_bins=0)
    np.testing.assert_array_equal(prof_off["y_smooth"].to_numpy(), prof_none["y_smooth"].to_numpy())
    # The frozen end differs from the unfrozen one.
    assert not np.allclose(prof_off["pos_lat"].to_numpy()[-10:], prof_m["pos_lat"].to_numpy()[-10:])


def test_edge_freeze_config_default_and_legacy_override():
    config = trajlab.PipelineConfig()
    assert config.alignment.edge_freeze_m == 0.0 and config.alignment.edge_freeze_bins is None
    legacy = trajlab.PipelineConfig(align_edge_freeze_bins=4)
    assert legacy.alignment.edge_freeze_bins == 4
