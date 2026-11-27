# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Tests for the Montanino & Punzo platoon-consistency post-pass."""

import warnings

import numpy as np
import pandas as pd
import pytest

import trajlab
from trajlab.processing.pipeline import PipelineContext, run_steps
from trajlab.processing.kinematics.platoon import (
    build_leader_follower_tree,
    platoon_consistency_post_pass,
)


def _pairs(*pairs) -> pd.DataFrame:
    """Rows (follower, leader); leader None = no leader."""
    return pd.DataFrame(
        {"id": [f for f, _ in pairs], "id_front": [np.nan if lead is None else lead for _, lead in pairs]}
    )


def test_tree_layers_follow_leaders():
    # 1 leads 2, 2 leads 3; 4 drives alone; 5 follows 1 and 3.
    tree = build_leader_follower_tree(_pairs((1, None), (2, 1), (3, 2), (4, None), (5, 1), (5, 3)))
    assert tree.layers == [[[1], [4]], [[2]], [[3]], [[5]]]
    assert tree.vehicle_layer == {1: 1, 2: 2, 3: 3, 4: 1, 5: 4}
    assert tree.circular_groups == []


def test_tree_circular_group_shares_one_layer():
    # 2 and 3 overtake each other (lead each other at different times); 4 follows 3.
    tree = build_leader_follower_tree(_pairs((1, None), (2, 1), (3, 2), (2, 3), (4, 3)))
    assert tree.circular_groups == [[2, 3]]
    assert tree.vehicle_layer == {1: 1, 2: 2, 3: 2, 4: 3}


def test_tree_ignores_unknown_leaders_and_self_references():
    tree = build_leader_follower_tree(_pairs((1, 99), (2, 2)))
    assert tree.layers == [[[1], [2]]]


def _leader_follower_frame(jump):
    """Leader at 20 m/s; follower 6 m (centres) behind, with a forward position jump of ``jump`` metres."""
    n, dt = 200, 0.1
    t = pd.date_range("2024-01-01", periods=n, freq="100ms", tz="UTC")
    x_lead = 100 + 20 * np.arange(n) * dt
    x_f = x_lead - 6.0
    x_f[100:104] += np.array([0.5, 1.0, 1.0, 0.5]) * jump
    frames = [
        pd.DataFrame({"id": vid, "datum": t, "pos_lon": x, "speed": 72.0, "acceleration": 0.0, "id_front": front,
                      "length": 4.5, "mp_reconstructed": False})
        for vid, x, front in ((1, x_lead, np.nan), (2, x_f, 1.0))
    ]  # fmt: skip
    df = pd.concat(frames, ignore_index=True)
    follower = df["id"] == 2
    df["clearance_front"] = np.nan
    df.loc[follower, "clearance_front"] = x_lead - x_f - 4.5
    return df, x_lead, x_f


def test_post_pass_restores_minimum_spacing():
    df, x_lead, x_f = _leader_follower_frame(jump=2.0)
    assert df["clearance_front"].min() < 0
    config = trajlab.MontaninoPunzoConfig(platoon_consistency=True)
    out, report = platoon_consistency_post_pass(df, config)

    follower = out[out["id"] == 2].sort_values("datum")
    clearance = x_lead - follower["pos_lon"].to_numpy() - 4.5
    assert clearance.min() >= config.h_min_m - 1e-6
    # Distance travelled is kept (Eq. 3k) and only the window was touched.
    assert follower["pos_lon"].iloc[-1] - follower["pos_lon"].iloc[0] == pytest.approx(x_f[-1] - x_f[0], abs=1e-6)
    changed = follower["mp_reconstructed"].to_numpy()
    assert 0 < changed.sum() < 30
    np.testing.assert_allclose(follower["pos_lon"].to_numpy()[~changed], x_f[~changed])
    # The leader is in layer 1 and is never changed.
    np.testing.assert_array_equal(out.loc[out["id"] == 1, "pos_lon"].to_numpy(), x_lead)
    assert report["layers"] == 2 and report["counters"]["vehicles_changed"] == 1


def test_post_pass_leaves_consistent_platoons_unchanged():
    df, _, _ = _leader_follower_frame(jump=0.0)
    out, report = platoon_consistency_post_pass(df, trajlab.MontaninoPunzoConfig(platoon_consistency=True))
    pd.testing.assert_frame_equal(out.sort_index(), df)
    assert report["counters"]["windows"] == 0


@pytest.fixture(scope="module")
def example_west():
    raw = trajlab.examples.synthetic_motorway()
    _, west = trajlab.estimate_ref_lines(raw)
    return raw[raw["orientation"] < 0], west


def _run(gdf, ref, **mp):
    config = trajlab.PipelineConfig(
        kinematics=trajlab.KinematicsConfig(method="montanino_punzo", mp=trajlab.MontaninoPunzoConfig(**mp))
    )
    context = PipelineContext(ref_line=ref)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_steps(gdf.copy(), config, context), context


def test_pipeline_platoon_step_on_example(example_west):
    gdf, ref = example_west
    base, base_ctx = _run(gdf, ref)
    out, ctx = _run(gdf, ref, platoon_consistency=True)
    base_status = {s["step"]: s["status"] for s in base_ctx.step_stats}
    status = {s["step"]: s["status"] for s in ctx.step_stats}
    assert base_status["platoon_consistency"] == "disabled"
    assert status["platoon_consistency"] == "ran"
    report = ctx.artifacts["mp_platoon"]
    assert report["layers"] >= 2
    assert set(report["tree"].vehicle_layer) == set(out["id"].unique())
    assert report["rows_below_h_min_after"] <= report["rows_below_h_min_before"]
    if report["rows_below_h_min_before"] == 0:
        # Nothing to enforce: the post-pass must not change anything.
        pd.testing.assert_frame_equal(out, base)


def test_platoon_step_skipped_when_grid_rate_differs(example_west, caplog):
    gdf, ref = example_west
    config = trajlab.PipelineConfig(
        kinematics=trajlab.KinematicsConfig(
            method="montanino_punzo", mp=trajlab.MontaninoPunzoConfig(platoon_consistency=True)
        ),
        resampling=trajlab.ResamplingConfig(rate_hz=5.0),
    )
    context = PipelineContext(ref_line=ref)
    with warnings.catch_warnings(), caplog.at_level("WARNING"):
        warnings.simplefilter("ignore")
        run_steps(gdf.copy(), config, context)
    assert "mp_platoon" not in context.artifacts
    assert "Platoon consistency skipped" in caplog.text
