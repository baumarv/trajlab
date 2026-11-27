# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Data-quality measures (``trajlab.analysis.quality``) on synthetic tracks with known noise."""

import numpy as np
import pandas as pd

from trajlab.analysis.quality import noise, physical, reference
from trajlab.analysis.quality.degradation import ar1_noise

DT = 0.1


def _track(n=600, v=25.0, sigma=0.0, tau=0.0, seed=0):
    t = np.arange(n) * DT
    rng = np.random.default_rng(seed)
    x = v * t + 0.05 * np.sin(0.2 * t)  # smooth motion
    if sigma:
        x = x + (ar1_noise(n, DT, sigma, tau, rng) if tau else rng.normal(0, sigma, n))
    return t, x


def test_residual_recovers_white_noise_sigma():
    t, x = _track(sigma=0.05, seed=1)
    r = noise.position_residual(t, x, trend_s=4.0)
    m = noise.noise_model(r, DT)
    # a 4-s cubic trend keeps almost all of the white noise in the residual
    assert 0.042 < m["sigma"] < 0.052
    assert m["kind"] == "white" and abs(m["rho1"]) < 0.15


def test_noise_model_detects_coloured_noise_and_jumps():
    t, x = _track(sigma=0.05, tau=0.5, seed=2)
    m = noise.noise_model(noise.position_residual(t, x), DT)
    assert m["kind"] == "coloured" and m["rho1"] > 0.5 and m["tau_s"] > 0.1
    t, x = _track(sigma=0.01, seed=3)
    x[[100, 250, 400, 450]] += 1.0
    assert noise.noise_model(noise.position_residual(t, x), DT)["kind"] == "jumps"


def test_clean_track_has_tiny_residual():
    t, x = _track()
    assert noise.noise_model(noise.position_residual(t, x), DT)["sigma"] < 1e-4


def test_band_power_finds_the_oscillation_band():
    t = np.arange(1200) * DT
    bp = noise.band_power(t, 0.5 * np.sin(2 * np.pi * 0.3 * t))
    assert bp["bp_0.2_0.5"] > 10 * bp["bp_1_2"] and abs(bp["bp_0.2_0.5"] - 0.125) < 0.03  # variance of the sine


def test_standstill_noise_and_consistency():
    t = np.arange(400) * DT
    rng = np.random.default_rng(4)
    v = np.where(t < 20, 0.0, 2.0)
    x = np.cumsum(v) * DT + rng.normal(0, 0.03, len(t))
    y = rng.normal(0, 0.02, len(t))
    s = noise.standstill_noise(t, x, y, v)
    assert 0.025 < s["still_sd_x"] < 0.035 and 0.015 < s["still_sd_y"] < 0.025 and s["still_s"] > 19
    # consistent motion: x = integral of v, v = integral of a
    a = np.full(len(t), 0.5)
    vv = 10 + 0.5 * t
    xx = 10 * t + 0.25 * t**2
    c = noise.kinematic_consistency(t, xx, vv, a)
    assert c["drift_x_m"] < 1e-3 and c["drift_v_ms"] < 1e-9
    c2 = noise.kinematic_consistency(t, xx, 1.1 * vv, a)  # speed 10 % too high, acceleration unchanged
    assert abs(c2["drift_v_ms"] - 0.25) < 1e-6 and c2["drift_x_m"] > 5.0


def test_length_stats_and_reference_jumps():
    L = np.r_[np.full(50, 4.5), np.full(50, 5.0)]
    r = np.zeros(100)
    r[60] = 0.8
    s = noise.length_stats(L, r)
    assert abs(s["length_range"] - 0.5) < 1e-9 and s["ref_point_jumps"] == 2


def test_overlaps_and_same_lane_overtakes():
    tk = np.repeat(np.arange(3), 2)
    traj = pd.DataFrame(
        {"vid": ["a", "b"] * 3, "tk": tk, "lane": 1, "length": 4.0, "x": [0.0, 10.0, 5.0, 8.0, 12.0, 11.0]}
    )
    ov = physical.overlaps(traj)
    assert len(ov) >= 1 and (ov["gap"] < 0).all()
    ot = physical.same_lane_overtakes(traj)
    assert len(ot) == 1 and ot.iloc[0]["tk"] == 2 and {ot.iloc[0]["a"], ot.iloc[0]["b"]} == {"a", "b"}


def test_reference_bands_merge_and_tests():
    v = np.r_[np.full(100, 5.0), np.full(10, 15.0), np.full(100, 25.0), np.full(100, 35.0)]
    edges, merged = reference.band_edges(v, min_n=50)
    assert merged == ["10-20"] and edges == (0.0, 10.0, 30.0, np.inf)
    assert list(reference.assign_band(np.array([5.0, 15.0, 31.0]), edges)) == ["0-10", "10-30", ">=30"]
    rng = np.random.default_rng(5)
    ref = rng.normal(0, 1, 5000)
    same = reference.exceedance_test(rng.normal(0, 1, 300), ref)
    worse = reference.exceedance_test(rng.normal(0.8, 1, 300), ref)
    assert same["pass"] and not worse["pass"] and 0.10 < same["bound"] < 0.14
    assert reference.ratio_test([1.4], [1.0])["pass"] and not reference.ratio_test([1.6], [1.0])["pass"]
    e = reference.envelope_test(-0.2, {"highd": -0.30, "exid": -0.07}, tol=0.05)
    assert e["pass"] and not reference.envelope_test(-0.5, {"highd": -0.30, "exid": -0.07}, tol=0.05)["pass"]
