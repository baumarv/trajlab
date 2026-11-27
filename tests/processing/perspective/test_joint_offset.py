# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Joint estimation of the lane geometry and the HGV offset (``joint_gmm``)."""

import numpy as np
import pytest
from scipy.optimize import minimize

from trajlab.processing.lanes.geometry import fit_restricted_gmm
from trajlab.processing.perspective.joint_offset import (
    _separate,
    fit_restricted_gmm_joint,
    hgv_lane_start_weights,
    joint_log_posterior,
    profile_diagnosis,
    right_lane_alpha,
)

LANES_CAR = [0.4, 0.35, 0.25]


def _window(delta, share, hgv_lanes, seed, n=6000, lane_delta=None):
    rng = np.random.default_rng(seed)
    nh = int(share * n)
    nc = n - nh
    lc = rng.choice(3, nc, p=LANES_CAR)
    yc = 2.0 + 3.6 * lc + rng.normal(0.0, 0.3, nc)
    lh = rng.choice(3, nh, p=hgv_lanes)
    off = np.asarray(lane_delta)[lh] if lane_delta is not None else delta
    yh = 2.0 + 3.6 * lh + off + rng.normal(0.0, 0.35, nh)
    return yc, yh


def _multistart(yc, yh, k=3, **kwargs):
    """Best posterior over offset start values (geometry started from a car-only restricted fit)."""
    base = fit_restricted_gmm(yc, k)
    best = None
    for d0 in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
        init = {"mu": base["mu"], "dmu": base["dmu"], "sigma2": base["sigma2"], "sigma2_h": base["sigma2"],
                "w": np.asarray(base["weights"]), "v": np.full(k, 1.0 / k), "delta": d0}  # fmt: skip
        f = fit_restricted_gmm_joint(yc, yh, k, init=init, alpha=right_lane_alpha(k), **kwargs)
        if best is None or f["log_posterior"] > best["log_posterior"]:
            best = f
    return best


@pytest.mark.parametrize("delta", [0.0, 0.8, -0.8, 1.6, -1.6, 2.2, -2.2])
@pytest.mark.parametrize("share", [0.03, 0.15, 0.30])
@pytest.mark.parametrize(
    "hgv_lanes", [[1, 0, 0], [0.7, 0.3, 0], [1 / 3, 1 / 3, 1 / 3]], ids=["lane1", "70-30", "uniform"]
)
def test_offset_recovery(delta, share, hgv_lanes):
    yc, yh = _window(delta, share, hgv_lanes, seed=int(100 * (delta + 3) + 10 * share))
    fit = _multistart(yc, yh)
    assert fit["delta"] == pytest.approx(delta, abs=0.1)
    assert fit["dmu"] == pytest.approx(3.6, abs=0.05)
    assert fit["mu"] == pytest.approx(2.0, abs=0.05)


def test_single_start_ambiguity_is_documented():
    """Without remedies, delta and delta - dmu explain HGVs that all drive in one lane equally well."""
    yc, yh = _window(2.2, 0.15, [1, 0, 0], seed=1)
    fit = fit_restricted_gmm_joint(yc, yh, 3)
    assert fit["delta"] == pytest.approx(2.2 - 3.6, abs=0.1)  # HGVs read as lane 2 with -1.4 m


def test_lane_offsets_with_opposite_signs():
    yc, yh = _window(0.0, 0.25, [0.5, 0.5, 0.0], seed=3, lane_delta=[1.0, -1.0, 0.0])
    fit = fit_restricted_gmm_joint(yc, yh, 3, lane_offsets=True, lane_tau=1.0, alpha=right_lane_alpha(3))
    assert fit["delta"][0] == pytest.approx(1.0, abs=0.1)
    assert fit["delta"][1] == pytest.approx(-1.0, abs=0.1)


def test_lane_without_hgvs_falls_back_to_the_common_offset():
    yc, yh = _window(0.0, 0.2, [0.6, 0.4, 0.0], seed=4, lane_delta=[1.2, 1.2, 0.0])
    fit = fit_restricted_gmm_joint(yc, yh, 3, lane_offsets=True, lane_tau=0.5)
    assert np.all(np.isfinite(fit["delta"]))
    assert fit["delta"][2] == pytest.approx(fit["delta_bar"], abs=1e-6)  # no HGV in lane 3: prior only
    assert fit["delta"][0] == pytest.approx(1.2, abs=0.1)


def test_lane_with_hgvs_but_no_cars_stays_finite():
    """Lane 3 has HGVs but no cars: its centre comes from the spacing, its offset must not diverge."""
    rng = np.random.default_rng(5)
    yc = 2.0 + 3.6 * rng.choice(2, 3000) + rng.normal(0, 0.3, 3000)
    lh = rng.choice(3, 600, p=[0.5, 0.2, 0.3])
    yh = 2.0 + 3.6 * lh + 0.9 + rng.normal(0, 0.35, 600)
    fit = fit_restricted_gmm_joint(yc, yh, 3, lane_offsets=True, lane_tau=0.5)
    assert np.all(np.isfinite(fit["delta"])) and np.max(np.abs(fit["delta"])) < 2.0
    assert fit["delta"][2] == pytest.approx(0.9, abs=0.2)


def test_em_fixed_point_matches_numerical_optimisation():
    """The ECM fixed point is a stationary point of the log posterior: a numerical optimiser started there
    cannot improve it and stays at the same parameters."""
    yc, yh = _window(1.1, 0.2, [0.7, 0.3, 0.0], seed=6, n=600)
    k = 3
    alpha = right_lane_alpha(k)
    fit = fit_restricted_gmm_joint(yc, yh, k, alpha=alpha, tol=1e-12, max_iter=5000)

    def unpack(x):
        w = np.exp(np.r_[0.0, x[5 : 5 + k - 1]])
        v = np.exp(np.r_[0.0, x[5 + k - 1 :]])
        return {"mu": x[0], "dmu": x[1], "sigma2": np.exp(x[2]), "sigma2_h": np.exp(x[3]), "delta": x[4],
                "w": w / w.sum(), "v": v / v.sum()}  # fmt: skip

    def pack(f):
        w, v = np.maximum(f["w"], 1e-12), np.maximum(f["v"], 1e-12)
        return np.r_[f["mu"], f["dmu"], np.log(f["sigma2"]), np.log(f["sigma2_h"]), f["delta"],
                     np.log(w[1:] / w[0]), np.log(v[1:] / v[0])]  # fmt: skip

    def neg(x):
        return -joint_log_posterior(yc, yh, unpack(x), k, alpha=alpha)

    x0 = pack(fit)
    res = minimize(neg, x0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
    assert -res.fun <= -neg(x0) + 1e-3  # no better point nearby
    assert unpack(res.x)["delta"] == pytest.approx(fit["delta"], abs=0.01)
    assert unpack(res.x)["dmu"] == pytest.approx(fit["dmu"], abs=0.01)


def test_profile_diagnosis():
    grid = np.linspace(-3, 3, 121)
    uni = -((grid - 1.0) ** 2) * 200
    assert not profile_diagnosis(grid, uni)["multimodal"]
    bi = np.maximum(-((grid - 1.0) ** 2) * 200, -((grid + 2.0) ** 2) * 200 - 5.0)
    d = profile_diagnosis(grid, bi)
    assert (
        d["multimodal"] and d["second_mode"] == pytest.approx(-2.0, abs=0.06) and d["gap"] == pytest.approx(5, abs=0.5)
    )


def test_separation_projection():
    """Weighted projection onto delta_j - delta_{j+1} <= gap: feasible input unchanged, violators pooled."""
    x = np.array([-1.2, 1.2, 0.0])
    assert np.allclose(_separate(x, np.ones(3), 1.1), [-1.2, 1.15, 0.05])
    assert np.allclose(_separate(x, np.ones(3), 1.5), x)
    y = _separate(np.array([0.8, -2.0, -2.0]), np.array([1.0, 9.0, 1.0]), 1.1)
    assert np.all(y[:-1] - y[1:] <= 1.1 + 1e-12) and y[0] - y[1] == pytest.approx(1.1)
    assert np.allclose(_separate(x, np.ones(3), np.inf), x)


def test_left_lane_exclusion_keeps_hgv_weight_zero():
    """Lane-2 HGVs at +1.2 m could also be read as lane-3 HGVs at -2.4 m; without HGVs in the left lane
    of three, only the first reading remains."""
    v0 = hgv_lane_start_weights(3)
    assert v0[-1] == 0.0 and hgv_lane_start_weights(2)[-1] > 0 and hgv_lane_start_weights(3, False)[-1] > 0
    yc, yh = _window(0.0, 0.25, [0.5, 0.5, 0.0], seed=7, lane_delta=[-1.2, 1.2, 0.0])
    base = fit_restricted_gmm(yc, 3)
    init = {"mu": base["mu"], "dmu": base["dmu"], "sigma2": base["sigma2"], "sigma2_h": base["sigma2"],
            "w": np.asarray(base["weights"]), "v": v0, "delta": np.array([-1.5, 1.5, 0.0])}  # fmt: skip
    fit = fit_restricted_gmm_joint(yc, yh, 3, lane_offsets=True, lane_tau=1.0, alpha=right_lane_alpha(3), init=init)
    assert fit["v"][-1] < 1e-12
    assert fit["delta"][0] == pytest.approx(-1.2, abs=0.1) and fit["delta"][1] == pytest.approx(1.2, abs=0.1)


@pytest.mark.parametrize("scope", ["global", "lane", "piecewise"])
def test_pipeline_joint_gmm_scopes(scope):
    """End to end on a synthetic road with slow HGVs shifted by +1.6 m (measured error model)."""
    import contextlib
    import io
    import warnings

    import trajlab

    from tests.scenarios import degraded_scenario

    sc, _ = degraded_scenario("hgv_lanes", 0, 1.6)
    cfg = trajlab.PipelineConfig.from_dict({
        "kinematics": {"method": "savgol"}, "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
        "perspective": {"correction": "joint_gmm", "joint_offset_scope": scope, "joint_profile": False},
    })  # fmt: skip
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        out = trajlab.run_pipeline(sc.gdf, sc.ref_line, cfg)
    meta = trajlab.run_metadata(out)["perspective"]
    assert meta["applied"] and meta["delta_global"] == pytest.approx(1.7, abs=0.15)
    if scope == "lane":
        assert meta["delta_lane"][0] == pytest.approx(1.7, abs=0.2)  # HGVs drive in lane 1
    if scope == "piecewise":
        assert np.all(np.abs(np.asarray(meta["delta_section"]["delta"]) - 1.7) < 0.3)


@pytest.mark.parametrize("scope", ["global", "lane"])
def test_fixed_estimate_reproduces_the_shift(scope):
    """``joint_estimate`` (estimate of an earlier run) gives the same corrected positions without estimating."""
    import contextlib
    import io
    import warnings

    import trajlab

    from tests.scenarios import degraded_scenario

    sc, _ = degraded_scenario("hgv_lanes", 0, 1.6)
    base = {"kinematics": {"method": "savgol"}, "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
            "lanes": {"enabled": False}, "lane_change": {"enabled": False}}  # fmt: skip
    persp = {"correction": "joint_gmm", "joint_offset_scope": scope, "joint_profile": False}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        a = trajlab.run_pipeline(sc.gdf, sc.ref_line, trajlab.PipelineConfig.from_dict({**base, "perspective": persp}))
        meta = trajlab.run_metadata(a)["perspective"]
        est = {k: meta[k] for k in ("delta_global", "delta_lane") if meta.get(k) is not None}
        cfg = trajlab.PipelineConfig.from_dict({**base, "perspective": {**persp, "joint_estimate": est}})
        b = trajlab.run_pipeline(sc.gdf, sc.ref_line, cfg)
    assert trajlab.run_metadata(b)["perspective"]["source"] == "config"
    assert np.allclose(a["pos_lat"].to_numpy(), b["pos_lat"].to_numpy(), atol=1e-6)
