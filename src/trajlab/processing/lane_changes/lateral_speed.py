# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Smoothed lateral speed of one vehicle: median filter and symmetric exponential smoothing (SEWMA).

The lateral speed ``d pos_lat / dt`` [m/s] is median-filtered and smoothed with the symmetric exponential kernel
(SEWMA) of Thiemann, Treiber & Kesting (2008). Filter widths are given in seconds and converted to samples with the
vehicle's median sampling interval. ``maneuvers.detect_lane_changes`` thresholds the result.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.signal import medfilt

from trajlab import conventions as C
from trajlab.processing.kinematics.savgol import odd_window
from trajlab.typing import FloatArray


# ==============================================================================
# 1. SEWMA FILTER
# ==============================================================================
#: Default kernel width T of the symmetric exponential smoothing in seconds
#: (``conventions.SEWMA_WIDTH_DEFAULT_SEC``).
SEWMA_WIDTH_DEFAULT_SEC = C.SEWMA_WIDTH_DEFAULT_SEC


def sewma_alpha(width_sec: float, dt_s: float) -> float:
    """Return the per-sample decay factor ``alpha = exp(-dt / T)`` of a SEWMA kernel of width ``T``.

    Thiemann et al. (2008) write the kernel as ``exp(-|i - k| / Delta)`` with ``Delta = T / dt`` samples;
    ``alpha ** |k|`` is the same kernel.

    Args:
        width_sec: Kernel width ``T`` [s].
        dt_s: Sampling interval ``dt`` [s].

    Returns:
        The decay factor per sample, in ``(0, 1)`` for positive arguments.
    """
    return float(np.exp(-dt_s / width_sec))


def sewma_width_from_alpha(alpha: float, rate_hz: float = 30.0) -> float:
    """Return the kernel width that a per-sample decay factor has at a given sampling rate.

    Inverse of ``sewma_alpha``: ``T = -dt / ln(alpha)`` with ``dt = 1 / rate_hz``.

    Args:
        alpha: Per-sample decay factor, in ``(0, 1)``.
        rate_hz: Sampling rate [Hz].

    Returns:
        Kernel width ``T`` [s].
    """
    return -(1.0 / rate_hz) / float(np.log(alpha))


def sewma_filter(data: npt.ArrayLike, alpha: float = 0.8, window_size: int = 5) -> FloatArray:
    """Smooth a 1-D signal with the symmetric exponentially weighted moving average (SEWMA).

    The signal is convolved with an exponentially decaying kernel that is symmetric (causal and anti-causal at the
    same time). This avoids the phase shift of a one-sided EWMA, so the peaks of the lateral speed during a lane
    change are not delayed.

    The kernel weight at offset ``k`` is ``alpha ** |k|``, normalized so the filtered values lie in the same range
    as the input. This is the symmetric exponential kernel of Thiemann, Treiber & Kesting (2008),
    ``exp(-|k| / Delta)`` with ``Delta = T / dt`` samples. ``alpha`` is per sample: the same ``alpha`` means a
    different width in seconds at another sampling rate, so the pipeline derives it from a width in seconds
    (``sewma_alpha``). Thiemann et al. truncate the kernel at ``3 * Delta``; here the half-width ``window_size`` is
    set separately.

    Args:
        data: 1-D signal values (for example the lateral speed [m/s]).
        alpha: Per-sample decay factor, in ``(0, 1)``. Higher values give the distant samples more weight (wider
            kernel, more smoothing).
        window_size: Half-width of the kernel in samples; the full kernel spans ``2 * window_size + 1`` samples. It
            is clamped so that the kernel does not exceed the data length.

    Returns:
        The smoothed signal, same length as ``data`` (the input as float array if it is empty).
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n == 0:
        return data

    w = min(window_size, max(0, (n - 1) // 2))
    offsets = np.arange(-w, w + 1)
    weights = alpha ** np.abs(offsets)

    numerator = np.convolve(data, weights, mode="same")
    denominator = np.convolve(np.ones_like(data), weights, mode="same")
    filtered = numerator / denominator

    return filtered


# ==============================================================================
# 2. SMOOTHED LATERAL SPEED
# ==============================================================================
def _odd_samples(seconds: float, dt_s: float, minimum: int = 1) -> int:
    """Convert a duration [s] at sampling interval ``dt_s`` [s] to an odd number of samples (at least ``minimum``)."""
    return odd_window(seconds / dt_s if dt_s > 0 else minimum, minimum)


def smooth_lateral_speed(
    t_seconds: npt.ArrayLike,
    lat: npt.ArrayLike,
    median_kernel_sec: float = 0.167,
    sewma_halfwidth_sec: float = 0.5,
    sewma_width_sec: float = SEWMA_WIDTH_DEFAULT_SEC,
    alpha: float | None = None,
) -> FloatArray:
    """Return the smoothed lateral speed of one track, as the lane-change detector computes it.

    ``d lat / dt`` (``np.gradient``), median-filtered over ``median_kernel_sec`` (odd number of samples) and
    smoothed with the symmetric exponential kernel (SEWMA, width ``sewma_width_sec``, half-width
    ``sewma_halfwidth_sec``) of Thiemann, Treiber & Kesting (2008); widths in seconds, converted with the track's
    median sampling interval. Used by ``detect_lane_changes`` and by the merge detection of
    ``trajlab.analysis`` (which passes the lateral position relative to the auxiliary lane's centre
    line).

    Args:
        t_seconds: Sample times [s], increasing.
        lat: Lateral position [m], same length.
        median_kernel_sec: Width of the median filter [s], rounded to an odd number of samples.
        sewma_halfwidth_sec: Half-width of the SEWMA kernel [s].
        sewma_width_sec: Kernel width ``T`` of the SEWMA [s].
        alpha: Per-sample SEWMA decay factor that overrides ``sewma_width_sec`` (deprecated path of
            ``detect_lane_changes``); None derives it from ``sewma_width_sec``.

    Returns:
        Smoothed lateral speed [m/s], same length as ``lat``; all NaN for fewer than 5 samples or a non-positive
        median sampling interval.
    """
    t_seconds = np.asarray(t_seconds, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if len(t_seconds) < 5:
        return np.full(len(lat), np.nan)
    dt_s = float(np.median(np.diff(t_seconds)))
    if not dt_s > 0:
        return np.full(len(lat), np.nan)
    lat_velocity = np.gradient(lat, t_seconds)
    med_kernel = _odd_samples(median_kernel_sec, dt_s)
    sewma_halfwidth = max(0, int(round(sewma_halfwidth_sec / dt_s)))
    med_filtered = medfilt(lat_velocity, kernel_size=med_kernel) if med_kernel > 1 else lat_velocity
    # alpha from the nominal rate (1 / median dt rounded to 0.01 Hz): timestamps
    # quantised to microseconds or milliseconds would otherwise shift alpha.
    nominal_dt_s = 1.0 / round(1.0 / dt_s, 2)
    alpha_veh = alpha if alpha is not None else sewma_alpha(sewma_width_sec, nominal_dt_s)
    return sewma_filter(med_filtered, alpha=alpha_veh, window_size=sewma_halfwidth)


__all__ = [
    "SEWMA_WIDTH_DEFAULT_SEC",
    "sewma_alpha",
    "sewma_filter",
    "sewma_width_from_alpha",
    "smooth_lateral_speed",
]
