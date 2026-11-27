# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Montanino & Punzo (2013/2015) reconstruction: unit tests per step and a synthetic-truth test."""

import numpy as np
import pandas as pd
import pytest

import trajlab
from tests.conftest import run_pipeline_quietly
from trajlab.config import MontaninoPunzoConfig
from trajlab.processing.kinematics import montanino_punzo as mp

DT = 0.1


def _truth(fs: float = 30.0, duration: float = 60.0):
    """Smooth longitudinal motion: 25 m/s, braking to ~13 m/s, then accelerating to ~22 m/s.

    The acceleration changes smoothly (cosine ramps), so the true jerk is
    bounded. Returns ``(t, x, v, a)`` sampled at ``fs``.
    """
    t = np.arange(0, duration + 1e-9, 1.0 / fs)

    def bump(t0, length, amplitude):
        tau = np.clip((t - t0) / length, 0.0, 1.0)
        return amplitude * np.sin(np.pi * tau) ** 2

    a = bump(10.0, 8.0, -3.0) + bump(30.0, 10.0, 1.8)
    v = 25.0 + np.cumsum(a) / fs
    x = np.cumsum(v) / fs
    return t, x - x[0], v, a


def _noisy(x: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = x + rng.normal(0.0, 0.02, x.size)  # 2 cm noise
    for start, length, jump in ((300, 3, 0.6), (700, 5, -0.9), (1200, 2, 0.3), (1500, 4, 1.0)):
        noisy[start : start + length] += jump  # outlier bursts
    return noisy


@pytest.fixture(scope="module")
def reconstruction():
    """Truth, noisy input on the 10 Hz grid and the reconstruction."""
    t, x, v, a = _truth()
    times_ns = (t * 1e9).round().astype(np.int64)
    grid_ns, x_grid = mp.mp_bin_to_grid(times_ns, _noisy(x), 10.0)
    t_grid = grid_ns / 1e9
    rec = mp.reconstruct_vehicle(x_grid, MontaninoPunzoConfig(), dt=DT)
    truth_x = np.interp(t_grid, t, x)
    return t_grid, x_grid, truth_x, rec


def _true_accel_at_grid(t_grid):
    t, _, _, a = _truth()
    # Eq. 1 accelerations are centred at t - dt.
    return np.interp(t_grid - DT, t, a)


def test_mp_closer_to_true_acceleration_than_raw_differences(reconstruction):
    t_grid, x_grid, _, rec = reconstruction
    _, a_raw = mp.mp_speed_acceleration(x_grid, DT)
    a_true = _true_accel_at_grid(t_grid)
    rmse = lambda e: float(np.sqrt(np.nanmean(e**2)))  # noqa: E731
    assert rmse(rec.a - a_true) < 0.5 * rmse(a_raw - a_true)
    assert rmse(rec.a - a_true) < 0.6  # m/s^2


def test_mp_preserves_distance(reconstruction):
    _, x_grid, _, rec = reconstruction
    assert abs((rec.x[-1] - rec.x[0]) - (x_grid[-1] - x_grid[0])) < 0.01


def test_mp_accelerations_within_reconstruction_bounds(reconstruction):
    _, _, _, rec = reconstruction
    assert np.nanmin(rec.a) >= -5.0 and np.nanmax(rec.a) <= 3.0


def test_mp_windows_respect_jerk_inversion_limit():
    """Inside every Step 3 window the polynomial has at most D = 1 jerk sign inversion per 1 s (Eq. 3j)."""
    t, x, _, _ = _truth()
    grid_ns, x_grid = mp.mp_bin_to_grid((t * 1e9).round().astype(np.int64), _noisy(x), 10.0)
    accepted = []
    original = mp.mp_reconstruct_window

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.ok:
            accepted.append(result)
        return result

    mp.mp_reconstruct_window = spy
    try:
        # paper value: windows are triggered
        rec = mp.reconstruct_vehicle(x_grid, MontaninoPunzoConfig(lowpass_cutoff_hz=1.0), dt=DT)
    finally:
        mp.mp_reconstruct_window = original
    assert rec.counters["windows"] == len(accepted) > 0
    assert all(r.jerk_inversions <= 1 for r in accepted)


# -----------------------------------------------------------------------------
# Unit tests per step
# -----------------------------------------------------------------------------
def test_outlier_spline_keeps_endpoints_and_distance():
    t = np.arange(60) * DT
    x = 25.0 * t
    x[30] += 1.0  # one position jump -> accelerations of +-100 m/s^2
    x_new, changed = mp.mp_remove_outliers(x, DT)
    assert changed[30] and changed.sum() <= 3
    assert x_new[0] == x[0] and x_new[-1] == x[-1]
    np.testing.assert_allclose(x_new[~changed], x[~changed])
    np.testing.assert_allclose(x_new[changed], 25.0 * t[changed], atol=1e-6)  # spline recovers the line
    _, a = mp.mp_speed_acceleration(x_new, DT)
    assert np.nanmax(np.abs(a)) < 1e-6


def test_lowpass_keeps_the_integral_and_damps_noise():
    rng = np.random.default_rng(3)
    v = 20.0 + rng.normal(0.0, 1.0, 400)
    for zero_phase in (True, False):
        out = mp.mp_lowpass_speed(v, 10.0, 1.0, 1, zero_phase)
        assert out.sum() == pytest.approx(v.sum(), abs=1e-6)
        assert np.std(out) < 0.6 * np.std(v)


def test_lowpass_default_cutoff_matches_the_config_default():
    """``mp_lowpass_speed``, the flat ``mp_reconstruct_vehicle`` and the config share the 0.5 Hz default."""
    import inspect

    v = 20.0 + np.random.default_rng(4).normal(0.0, 1.0, 200)
    assert np.array_equal(mp.mp_lowpass_speed(v), mp.mp_lowpass_speed(v, 10.0, 0.5))
    assert inspect.signature(mp.mp_lowpass_speed).parameters["cutoff_hz"].default == 0.5
    assert inspect.signature(mp.mp_reconstruct_vehicle).parameters["lowpass_cutoff_hz"].default == 0.5
    assert MontaninoPunzoConfig().lowpass_cutoff_hz == 0.5


def test_window_search_returns_k_star_of_the_paper():
    """Hand-made Eq. 2 example: the first candidate fails the look-ahead check (d), the next one passes.

    v(t*-1) = 20 m/s, outlier at t* = 3 (v jumps to 23), then the speeds
    return. j = 1: v(t*+1) = 20.1 is in the cone from 20 (slope 0.5 m/s^2),
    but v(t*+2) = 22 jumps by 19 m/s^2 -> (d) fails. j = 2: v(t*+2) = 22 is
    outside the cone from v(t*-1) (6.7 m/s^2) -> (c) fails. j = 3: v = 20.2
    is in the cone (0.5 m/s^2) and the next five speeds stay within it.
    """
    v = np.array([np.nan, 20.0, 20.0, 23.0, 20.1, 22.0, 20.2, 20.2, 20.25, 20.3, 20.3, 20.35, 20.4])
    t_star = 3
    k = mp.mp_find_reconstruction_window(v, t_star - 1 + 1, DT, -3.0, 2.0, 5)
    # Note: t* is the index of the first unphysical acceleration a(t*) = (v[3]-v[2])/dt.
    assert k == 3


def test_infeasible_window_is_enlarged():
    """A window whose shortest candidate cannot satisfy Eq. 3 is enlarged to the next compatible end.

    Noise added directly at 10 Hz (no bin averaging) makes the first
    candidate windows infeasible often enough.
    """
    _, x, _, _ = _truth(fs=10.0)
    rec = mp.reconstruct_vehicle(_noisy(x, seed=1), MontaninoPunzoConfig(lowpass_cutoff_hz=1.0), dt=DT)  # paper
    assert rec.counters["windows_enlarged"] > 0
    assert rec.counters["windows_failed"] == 0
    # Directly: a two-step window across a 6 m/s speed jump violates Eq. 3i (a_rec <= 3 m/s^2).
    v = np.array([np.nan, 20.0, 20.0, 20.0, 26.0, 26.0, 26.0, 26.0])
    xx = mp._positions_from_speed(0.0, v, DT)
    vv, aa = mp.mp_speed_acceleration(xx, DT)
    assert not mp.mp_reconstruct_window(xx, vv, aa, 4, 1, DT).ok


def test_track_kinematics_grid_values_and_monotone_native_mapping():
    """Grid values on whole multiples of 0.1 s; native values from PCHIP stay between neighbouring grid values."""
    t, x, v, _ = _truth()
    times_ns = (t * 1e9).round().astype(np.int64) + 7_000_000  # native times off the grid
    res = mp.reconstruct_track(times_ns, _noisy(x), MontaninoPunzoConfig())
    assert (res.grid_ns % 100_000_000 == 0).all()
    true_v = np.interp(res.grid_ns / 1e9, t + 0.007, v)
    assert np.median(np.abs(res.grid_speed_mps - true_v)) < 0.3

    t_grid = res.grid_ns / 1e9
    t_nat = times_ns / 1e9
    inside = (t_nat > t_grid[0]) & (t_nat < t_grid[-1])
    i = np.searchsorted(t_grid, t_nat[inside]) - 1
    for native, grid in ((res.speed_mps, res.grid_speed_mps), (res.acceleration, res.grid_acceleration)):
        lo = np.minimum(grid[i], grid[i + 1]) - 1e-9
        hi = np.maximum(grid[i], grid[i + 1]) + 1e-9
        assert ((native[inside] >= lo) & (native[inside] <= hi)).all()


def test_pipeline_output_takes_the_10hz_reconstruction(synthetic):
    """With equal rates, the output rows hold the grid values of the reconstruction (no round trip)."""
    from trajlab.processing.pipeline import MP_GRID_ARTIFACT, PipelineContext, run_steps
    from trajlab.processing.surroundings.resampling import _to_ns

    config = trajlab.PipelineConfig(kinematics=trajlab.KinematicsConfig(method="montanino_punzo"))
    context = PipelineContext(ref_line=synthetic.ref_line)
    with _quiet():
        out = run_steps(synthetic.gdf.copy(), config, context)
    reconstructed = out[out["id"].isin(context.artifacts[MP_GRID_ARTIFACT])]
    n_vehicles = reconstructed["id"].nunique()
    assert n_vehicles > 0
    assert context.artifacts["mp_counters"]["output_rows_from_grid"] >= len(reconstructed) - 2 * n_vehicles
    vid, res = next(iter(context.artifacts[MP_GRID_ARTIFACT].items()))
    veh = out[out["id"] == vid]
    t_ns = _to_ns(veh["datum"])
    hit = np.isin(t_ns, res.grid_ns)
    g = np.searchsorted(res.grid_ns, t_ns[hit])
    np.testing.assert_allclose(veh["pos_lon"].to_numpy()[hit], res.grid_pos_lon[g])
    np.testing.assert_allclose(veh["acceleration"].to_numpy()[hit], res.grid_acceleration[g])


def _quiet():
    import contextlib
    import warnings

    @contextlib.contextmanager
    def ctx():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield

    return ctx()


# -----------------------------------------------------------------------------
# Pipeline integration
# -----------------------------------------------------------------------------
def test_pipeline_montanino_punzo_on_synthetic(synthetic):
    """With method="montanino_punzo" the constant-speed vehicles keep their speed, and the flag column exists."""
    config = trajlab.PipelineConfig(kinematics=trajlab.KinematicsConfig(method="montanino_punzo"))
    out = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, config)
    assert "mp_reconstructed" in out.columns
    true_speed = pd.Series({v.id: v.speed * 3.6 for v in synthetic.vehicles})
    err = (out["speed"] - out["id"].map(true_speed)).abs()
    assert err.median() < 0.1 and err.max() < 1.0


def test_montanino_punzo_is_the_default(synthetic_out):
    assert trajlab.PipelineConfig().kinematics.method == "montanino_punzo"
    assert "mp_reconstructed" in synthetic_out.columns


def test_savgol_has_no_mp_column(synthetic):
    config = trajlab.PipelineConfig(kinematics=trajlab.KinematicsConfig(method="savgol"))
    out = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, config)
    assert "mp_reconstructed" not in out.columns


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="method"):
        trajlab.KinematicsConfig(method="kalman")


def test_25hz_track_ends_create_no_spurious_windows():
    """At 25 Hz a 0.1 s bin holds 2 or 3 samples; one-sided end bins must not bias the speed (regression)."""
    t = np.arange(0.0, 20.0, 1.0 / 25.0)
    times_ns = (t * 1e9).round().astype(np.int64)
    res = mp.reconstruct_track(times_ns, 27.0 * t, MontaninoPunzoConfig())
    np.testing.assert_allclose(res.grid_speed_mps, 27.0, atol=1e-6)
    assert res.counters.get("windows", 0) == 0 and res.counters.get("windows_failed", 0) == 0


def test_bin_to_grid_drifting_10hz_clock_keeps_the_whole_track():
    """Drone recording with a 9.99 Hz native clock, one sample per bin, offsets drifting through ±50 ms.

    The grid must span the native track (no end bins dropped) and hold the interpolated positions.
    """
    t_ns = (1_600_000_000_000_000_000 + 35_200_000 + np.arange(400) * 100_100_000).astype(np.int64)
    x = 30.0 * (t_ns - t_ns[0]) / 1e9  # 108 km/h
    grid_ns, x_grid = mp.mp_bin_to_grid(t_ns, x, 10.0)
    assert grid_ns[0] - t_ns[0] < 100_000_000 and t_ns[-1] - grid_ns[-1] < 100_000_000
    assert np.allclose(x_grid, 30.0 * (grid_ns - t_ns[0]) / 1e9, atol=1e-6)
    kin = mp.reconstruct_track(t_ns, x, MontaninoPunzoConfig())
    assert np.allclose(kin.speed_mps, 30.0, atol=0.05) and np.abs(kin.acceleration).max() < 0.05


def test_flat_signatures_give_the_config_results():
    """The former flat signatures (kept for older code) return exactly what the config functions return."""
    t, x, _, _ = _truth()
    times_ns = (t * 1e9).round().astype(np.int64)
    x_noisy = _noisy(x, seed=2)
    config = MontaninoPunzoConfig(lowpass_cutoff_hz=1.0, edge_method="gust", max_window_sec=5.0)
    flat = config.reconstruction_params()
    new = mp.reconstruct_track(times_ns, x_noisy, config, vehicle_id=7)
    old = mp.mp_track_kinematics(times_ns, x_noisy, config.rate_hz, vehicle_id=7, **flat)
    for name in ("pos_lon", "speed_mps", "acceleration", "reconstructed", "grid_ns", "grid_pos_lon"):
        assert np.array_equal(getattr(new, name), getattr(old, name))
    assert new.counters == old.counters and new.counters["windows"] > 0
    x_grid = new.grid_pos_lon
    step3 = {k: flat[k] for k in ("window_a_min", "window_lookahead", "phi", "max_window_s", "h_min")}
    counters_new, counters_old = {}, {}
    x_new, mask_new = mp.reconstruct_constrained_windows(x_noisy[::3], config, dt=DT, counters=counters_new)
    x_old, mask_old = mp.mp_constrained_reconstruction(x_noisy[::3], DT, counters=counters_old, **step3)
    assert np.array_equal(x_new, x_old) and np.array_equal(mask_new, mask_old) and counters_new == counters_old
    rec = mp.mp_reconstruct_vehicle(x_grid, DT, **flat)
    assert np.array_equal(rec.x, mp.reconstruct_vehicle(x_grid, config).x)
