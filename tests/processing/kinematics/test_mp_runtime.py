# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""M&P run time on a pathological track.

A position signal with a 1 Hz, 1 m oscillation makes many Eq. 3 windows infeasible. Before the fix SLSQP
spent its full iteration budget on every infeasible window and every enlargement (17.9 s for 70 s of track,
> 30 s for the 140 s used here); with the LP feasibility pre-check the same reconstruction takes about 2 s
and gives the same result.
"""

import time

import numpy as np

from trajlab.config import PipelineConfig
from trajlab.processing.kinematics import montanino_punzo as K


def _track(duration_s=140.0):
    t = np.arange(0.0, duration_s, 0.1)
    return (t * 1e9).astype(np.int64) + 1_700_000_000_000_000_000, 25.0 * t + np.sin(2 * np.pi * t)


def test_pathological_track_finishes_quickly():
    t_ns, x = _track()
    config = PipelineConfig().kinematics.mp
    t0 = time.perf_counter()
    res = K.reconstruct_track(t_ns, x, config)
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"M&P took {elapsed:.1f} s on the pathological track"
    assert res.counters["windows_enlarged"] > 300  # the track still exercises many infeasible windows
    assert np.isfinite(res.acceleration).all()


def test_window_search_is_bounded_by_the_maximum_window():
    """Bounding the search by max_j gives the same window whenever it is not longer than max_j (the caller
    rejects longer ones), and None otherwise."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        v = 25.0 + np.cumsum(rng.normal(0.0, 0.6, 600))
        t_star = int(rng.integers(5, 400))
        full = K.mp_find_reconstruction_window(v, t_star)
        bounded = K.mp_find_reconstruction_window(v, t_star, max_j=100)
        assert bounded == (full if full is not None and full <= 100 else None)


def test_lp_precheck_rejects_an_infeasible_window_without_slsqp(monkeypatch):
    """An entry acceleration far outside the bounds makes the window infeasible for every length."""
    x = np.cumsum(np.r_[np.full(30, 2.5), np.full(30, 4.0)])  # 25 -> 40 m/s in one step at 10 Hz
    v, a = K.mp_speed_acceleration(x, 0.1)
    called = []
    monkeypatch.setattr(K, "minimize", lambda *args, **kwargs: called.append(1))
    res = K.mp_reconstruct_window(x, v, a, 31, 5, 0.1)
    assert not res.ok and "end acceleration" in res.reason and not called


def test_lp_precheck_rejects_infeasible_interior_without_slsqp(monkeypatch):
    """End accelerations inside the bounds, but the distance cannot be covered within the acceleration bounds
    (constraint k): the LP pre-check rejects the window without calling SLSQP."""
    v = np.full(40, 25.0)
    x = np.cumsum(v) * 0.1
    x[20:] += 30.0  # 30 m of extra distance inside a 1.5 s window
    a = np.zeros(40)
    called = []
    monkeypatch.setattr(K, "minimize", lambda *args, **kwargs: called.append(1))
    res = K.mp_reconstruct_window(x, v, a, 15, 10, 0.1)
    assert not res.ok and "LP pre-check" in res.reason and not called
