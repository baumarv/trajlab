# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reconstruction strategies and the recovery test on synthetic inputs."""

import numpy as np

from trajlab.analysis.quality import recovery as RC
from trajlab.processing.kinematics.filters import hampel, kalman_rts, reconstruct_grid, tv_smooth

DT = 0.1


def _brake(n=400, v0=25.0, a_ev=-2.0, t_on=15.0, dur=3.0):
    t = np.arange(n) * DT
    a = np.where((t >= t_on) & (t < t_on + dur), a_ev, 0.0)
    v = v0 + np.cumsum(a) * DT
    return t, np.cumsum(v) * DT, v, a


def test_hampel_replaces_spikes_only():
    t, x, _, _ = _brake()
    y = x.copy()
    y[[50, 200, 300]] += 2.0
    clean, flagged = hampel(y, window=11, k=4.0)
    assert set(np.flatnonzero(flagged)) == {50, 200, 300}
    assert np.abs(clean - x).max() < 0.05


def test_kalman_rts_recovers_constant_acceleration():
    rng = np.random.default_rng(0)
    t = np.arange(300) * DT
    x = 10 * t + 0.5 * 1.0 * t**2
    z = x + rng.normal(0, 0.05, len(t))
    xs, vs, as_ = kalman_rts(z, DT, q=0.5, sigma_white=0.05)
    assert np.abs(vs[50:-50] - (10 + t[50:-50])).max() < 0.15
    assert abs(np.median(as_[50:-50]) - 1.0) < 0.05


def test_kalman_rts_with_coloured_noise_state_runs_and_is_smooth():
    rng = np.random.default_rng(1)
    t, x, v, a = _brake()
    z = RC.add_noise(x, {"sigma_white": 0.01, "kind": "ar", "par": 0.5, "sigma_col": 0.05}, rng)
    _, vs, as_ = kalman_rts(z, DT, q=3.0, sigma_white=0.01, sigma_ar=0.05, tau_ar=0.5)
    assert np.abs(vs[30:-30] - v[30:-30]).max() < 0.6 and np.isfinite(as_).all()


def test_tv_keeps_a_braking_step_sharper_than_a_low_pass():
    rng = np.random.default_rng(2)
    t, x, v, a = _brake(a_ev=-3.0, dur=2.0)
    z = x + rng.normal(0, 0.02, len(x))
    _, _, a_tv = tv_smooth(z, DT, lam=0.03, order=3)
    _, _, a_mp = reconstruct_grid(z, "mp", DT)
    w = (t > 14) & (t < 19)
    assert abs(a_tv[w].min() - (-3.0)) < abs(np.nanmin(a_mp[w]) - (-3.0))


def test_fit_noise_model_recovers_parameters():
    rng = np.random.default_rng(3)
    model = {"sigma_white": 0.02, "kind": "lp", "par": 0.5, "sigma_col": 0.1}
    tracks = [RC.add_noise(np.zeros(400), model, rng) for _ in range(300)]
    fit = RC.fit_noise_model(RC.residual_moments(tracks))
    assert fit["kind"] == "lp" and abs(fit["par"] - 0.5) <= 0.1
    assert abs(fit["sigma_col"] - 0.1) < 0.03 and abs(fit["sigma_white"] - 0.02) < 0.01 and fit["fit_error"] < 0.05


def test_recovery_and_selection_rule():
    model = {"sigma_white": 0.02, "kind": "lp", "par": 0.75, "sigma_col": 0.03}
    R = RC.run_recovery(
        {"mp": ("mp", {}), "tv3": ("tv", {"lam": 0.03, "order": 3})}, model, n_event=30, n_quiet=15, seed=0
    )
    S = RC.summarise(R)
    assert set(S.index) == {"mp", "tv3"} and S["detected"].min() > 0.8
    choice, reason = RC.select_method(S, order=["mp", "tv3"])
    assert choice in ("mp", "tv3") and ("chosen" in reason or "baseline" in reason)
    # the rule: an inadmissible method (false braking far above the baseline) is never chosen
    S2 = S.copy()
    S2.loc["tv3", "false_braking"] = 0.5
    S2.loc["tv3", "err_min_abs"] = 0.0
    assert RC.select_method(S2, order=["mp", "tv3"])[0] == "mp"


def test_noise_model_failures_are_explicit():
    """No coloured member -> ValueError; unknown noise kind -> ValueError."""
    import pytest

    white_only = {("white", 0.0): {1.0: 0.5, 2.0: 0.6, 4.0: 0.7}}
    with pytest.raises(ValueError, match="no coloured member"):
        RC.fit_noise_model({1.0: 0.1, 2.0: 0.12, 4.0: 0.15}, white_only)
    with pytest.raises(ValueError, match="unknown noise kind"):
        RC.noise_component("pink", 0.5, 10, np.random.default_rng(0))
    for kind, par in (("white", 0.0), ("ar", 0.5), ("lp", 0.5)):
        assert len(RC.noise_component(kind, par, 10, np.random.default_rng(0))) == 10
