# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The lane-change detector smooths with a kernel width in seconds, so its result does not depend on the rate."""

import warnings

import numpy as np
import pandas as pd
import pytest

import trajlab
from trajlab.processing.lanes.correction import (
    SEWMA_WIDTH_DEFAULT_SEC,
    detect_lane_changes,
    sewma_alpha,
    sewma_width_from_alpha,
)


def _lane_change(rate_hz: float, duration_s: float = 24.0, t0: float = 8.0, lc_s: float = 7.5) -> pd.DataFrame:
    """One vehicle moving 3.75 m to the left between t0 and t0 + lc_s at constant lateral speed (0.5 m/s).

    The lateral speed jumps at both ends, so the detected start and end
    depend on the width of the smoothing kernel in seconds.
    """
    t = np.arange(0.0, duration_s, 1.0 / rate_hz)
    tau = np.clip((t - t0) / lc_s, 0.0, 1.0)
    lat = 2.0 + 3.75 * tau
    return pd.DataFrame(
        {
            "id": 1,
            "datum": pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(t, unit="s"),
            "pos_lon": 25.0 * t,
            "pos_lat": lat,
            "lane": np.where(lat < 3.875, 1, 2),
            "speed": 90.0,
        }
    )


def _boundaries(rate_hz: float, **kwargs) -> tuple:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        events = detect_lane_changes(_lane_change(rate_hz), **kwargs)
    assert len(events) == 1
    ev = events.iloc[0]
    t0 = pd.Timestamp("2024-01-01")

    def sec(t):
        t = pd.Timestamp(t)
        return ((t.tz_convert(None) if t.tzinfo else t) - t0).total_seconds()

    return sec(ev["time_start"]), sec(ev["time_end"])


def test_default_width_is_alpha_09_at_30hz():
    assert sewma_alpha(SEWMA_WIDTH_DEFAULT_SEC, 1.0 / 30.0) == pytest.approx(0.9, abs=1e-12)
    assert sewma_width_from_alpha(0.9, 30.0) == pytest.approx(SEWMA_WIDTH_DEFAULT_SEC)


@pytest.mark.parametrize("rate_hz", [10.0, 25.0])
def test_detector_boundaries_are_rate_invariant(rate_hz):
    """Start and end at 10/25 Hz lie within one sample of the 30 Hz result."""
    start_30, end_30 = _boundaries(30.0)
    start, end = _boundaries(rate_hz)
    assert abs(start - start_30) <= 1.0 / rate_hz + 1e-9
    assert abs(end - end_30) <= 1.0 / rate_hz + 1e-9


def test_deprecated_alpha_warns_and_is_read_at_30hz():
    config = trajlab.PipelineConfig()
    config.lane_change.sewma_alpha = 0.8
    with pytest.warns(DeprecationWarning, match="30 Hz"):
        width = config.lane_change.effective_sewma_width_sec()
    assert width == pytest.approx(sewma_width_from_alpha(0.8, 30.0))
    with pytest.warns(DeprecationWarning, match="sewma_width_sec"):
        detect_lane_changes(_lane_change(30.0), alpha=0.9)


def _smoothed_pulse(rate_hz: float, alpha=None) -> tuple:
    """A short lateral-velocity pulse (Gaussian, sigma 0.15 s) smoothed at ``rate_hz``; values on the 10 Hz times."""
    from trajlab.processing.lanes.correction import sewma_filter

    t = np.arange(0.0, 6.0 + 1e-9, 1.0 / rate_hz)
    v = np.exp(-0.5 * ((t - 3.0) / 0.15) ** 2)
    a = alpha if alpha is not None else sewma_alpha(SEWMA_WIDTH_DEFAULT_SEC, 1.0 / rate_hz)
    halfwidth = int(round(0.5 * rate_hz))
    out = sewma_filter(v, alpha=a, window_size=halfwidth)
    t10 = np.arange(0.0, 6.0 + 1e-9, 0.1)
    return np.interp(t10, t, out)


def test_smoothing_in_seconds_gives_the_same_curve_at_every_rate():
    """With the width in seconds the smoothed pulse agrees across rates; a fixed per-sample alpha does not."""
    ref = _smoothed_pulse(30.0)
    new_err = np.max(np.abs(_smoothed_pulse(10.0) - ref))
    old_err = np.max(np.abs(_smoothed_pulse(10.0, alpha=0.9) - _smoothed_pulse(30.0, alpha=0.9)))
    assert new_err < 0.05
    assert old_err > 2 * new_err
