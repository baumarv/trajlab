# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Perspective bias of tall vehicles : estimation and lateral correction on a synthetic road."""

import warnings

import geopandas as gpd
import numpy as np
import pytest

import trajlab
from trajlab.processing.perspective import model as P
from trajlab.io.synthetic import ORIGIN, _stream, make_scenario
from trajlab.processing.pipeline import PipelineContext, run_steps

KAPPA = -0.08
D_C = -15.0  # lateral position of the camera's ground point in the projected pos_lat frame (m)


def _scenario():
    """Cars in lanes 1-3, HGVs in lanes 1 and 2; HGV positions displaced by kappa * (d - d_c)."""
    road, dur, v = 1200.0, 60.0, 25.0
    vehicles = []
    for lane, phase, first in ((1, 0.0, 100), (2, 50.0, 200), (3, 100.0, 300)):
        vehicles += _stream(first, lane, v, 160.0, phase, road, dur)
    for lane, phase, first in ((1, 80.0, 400), (2, 130.0, 500)):
        vehicles += _stream(first, lane, v, 160.0, phase, road, dur, vclass="Heavy Vehicle", length=16.0)
    sc = make_scenario(vehicles, road, dur, 30.0, noise_std=0.05, seed=4)
    hgv = (sc.gdf["class"] == "Heavy Vehicle").to_numpy()
    y = sc.gdf.geometry.y.to_numpy() - ORIGIN[1]
    y[hgv] += KAPPA * (y[hgv] - D_C)
    sc.gdf = sc.gdf.set_geometry(gpd.points_from_xy(sc.gdf.geometry.x, y + ORIGIN[1]), crs=sc.gdf.crs)
    return sc


def _run(sc, **perspective):
    config = trajlab.PipelineConfig(
        kinematics=trajlab.KinematicsConfig(method="savgol"),
        perspective=trajlab.PerspectiveConfig(**perspective) if perspective else None,
        resampling=trajlab.ResamplingConfig(rate_hz=None),
        surroundings=trajlab.SurroundingsConfig(enabled=False),
    )
    context = PipelineContext(ref_line=sc.ref_line)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_steps(sc.gdf.copy(), config, context), context


@pytest.fixture(scope="module")
def scenario():
    return _scenario()


def test_lateral_model_recovers_kappa_and_camera(scenario):
    out, _ = _run(scenario)
    fit = P.fit_lateral_model(P.class_offsets(out))
    assert fit["n_lanes"] == 2
    assert fit["kappa"] == pytest.approx(KAPPA, rel=0.10)
    assert fit["d_c_m"] == pytest.approx(D_C, abs=0.3)


def test_correction_removes_the_injected_offset(scenario):
    before, _ = _run(scenario)
    assert abs(P.summarise_offsets(P.class_offsets(before))["median_offset_m"]) > 1.0
    after, ctx = _run(scenario, correction="lateral_class_offset", kappa={"hgv": KAPPA}, d_c_m=D_C)
    assert abs(P.summarise_offsets(P.class_offsets(after))["median_offset_m"]) < 0.05
    assert ctx.artifacts["perspective"]["applied"] and ctx.artifacts["perspective"]["source"] == "config"


def test_correction_estimated_by_a_first_pass(scenario):
    after, ctx = _run(scenario, correction="lateral_class_offset")
    assert ctx.artifacts["perspective"]["source"] == "estimated"
    assert abs(P.summarise_offsets(P.class_offsets(after))["median_offset_m"]) < 0.1


def test_none_leaves_the_output_unchanged(scenario):
    a, _ = _run(scenario)
    b, _ = _run(scenario, correction="none", kappa={"hgv": KAPPA}, d_c_m=D_C)
    np.testing.assert_array_equal(a["pos_lat"].to_numpy(), b["pos_lat"].to_numpy())


def test_longitudinal_bound():
    b = P.longitudinal_bound(KAPPA, 0.0, 1000.0)
    assert b["assumed"] and b["ds_start_m"] == pytest.approx(-KAPPA * 500.0)


def test_constant_class_offset_removes_the_median_offset(scenario):
    after, ctx = _run(scenario, correction="constant_class_offset")
    assert ctx.artifacts["perspective"]["source"] == "estimated"
    off = P.class_offsets(after)
    assert abs(P.summarise_offsets(off)["median_offset_m"]) < 0.2
    # A constant shift cannot remove the lane-dependent part of the geometric offset.
    lanes = off[off["group"] == "hgv"].groupby("lane")["delta"].median()
    assert abs(lanes.iloc[1] - lanes.iloc[0]) > 0.2


def test_class_offset_empirical_iterates_to_a_small_residual(scenario):
    """The re-estimated shift leaves a residual HGV-minus-car offset below tol_m (sign check)."""
    after, ctx = _run(scenario, correction="class_offset_empirical")
    art = ctx.artifacts["perspective"]
    assert art["applied"] and art["source"] == "estimated"
    assert abs(art["residuals_m"][-1]) < 0.05 or len(art["residuals_m"]) == 4
    # Shift and the first (uncorrected) estimate have the same sign: the correction moves HGVs towards cars.
    assert np.sign(art["offset_m"]["hgv"]) == np.sign(art["residuals_m"][0])
    assert abs(P.summarise_offsets(P.class_offsets(after))["median_offset_m"]) < 0.2


def test_class_offset_empirical_guard_rejects_implausible_estimates(scenario):
    """An estimate above ``max_offset_m`` is not applied (safety limit against implausible offsets)."""
    before, _ = _run(scenario, correction="none")
    after, ctx = _run(scenario, correction="class_offset_empirical", max_offset_m=0.05)
    art = ctx.artifacts["perspective"]
    assert not art["applied"] and art["offset_m"] == {} and len(art["residuals_m"]) >= 1
    assert np.allclose(after["pos_lat"].to_numpy(), before["pos_lat"].to_numpy())
