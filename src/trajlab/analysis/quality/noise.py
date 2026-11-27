# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Noise estimation and kinematic consistency of reconstructed trajectories.

All functions work on one vehicle sampled on a regular grid (``t`` in s, positions in m). They estimate the
measurement error the later analyses see, after Punzo et al. (2011) and Montanino & Punzo (2015):

* ``position_residual``: positions minus a local cubic (Savitzky-Golay) trend over ``trend_s``. Its standard
  deviation estimates the noise above the trend's pass band; its lag-1 autocorrelation tells white from coloured noise.
* ``noise_model``: standard deviation, AR(1) correlation time, outlier share (robust z above 5) and kurtosis of a
  residual. ``kind`` is ``white`` (lag-1 autocorrelation below 0.3), ``coloured`` or ``jumps`` (outlier share above
  0.5 %).
* ``band_power``: power of a signal (e.g. the acceleration) in frequency bands (Welch).
* ``standstill_noise``: scatter of the positions while the vehicle stands (speed below ``v_max``), the cleanest
  measurement-noise estimate where standstill exists.
* ``kinematic_consistency``: position against integrated speed and speed against integrated acceleration over short
  windows (drift after ``window_s``), i.e. whether x, v and a belong to one motion.
* ``length_stats``: constancy of the vehicle length along a track, and jumps of the reference point (steps of the
  position residual above ``jump_m``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy.signal import savgol_filter, welch

from trajlab.processing.kinematics.savgol import odd_window as _odd
from trajlab.typing import FloatArray

#: Frequency bands [Hz] of ``band_power``.
BANDS = ((0.2, 0.5), (0.5, 1.0), (1.0, 2.0))


def position_residual(t: npt.ArrayLike, x: npt.ArrayLike, trend_s: float = 4.0, trim: bool = True) -> FloatArray:
    """Subtract the local cubic (Savitzky-Golay) trend from a position series.

    Args:
        t: Sample times [s], regular grid.
        x: Positions [m].
        trend_s: Length of the trend window [s].
        trim: Cut half a window at both ends (edge effects).

    Returns:
        The residual [m]; empty for fewer than 3 samples or a track shorter than two windows.
    """
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    if len(t) < 3:
        return np.array([])
    dt = float(np.median(np.diff(t)))
    n = _odd(trend_s / dt)
    if len(x) < 2 * n:
        return np.array([])
    r = x - savgol_filter(x, n, 3)
    h = n // 2
    return r[h:-h] if trim else r


def noise_model(residual: npt.ArrayLike, dt: float) -> dict[str, float | str | None]:
    """Characterise a residual series as a noise model.

    Args:
        residual: Residual series, e.g. from ``position_residual``; non-finite values are dropped.
        dt: Sampling interval [s].

    Returns:
        ``sigma`` (standard deviation, unit of the residual, e.g. [m]), ``rho1`` (lag-1 autocorrelation [-]),
        ``tau_s`` (AR(1) correlation time [s]), ``outlier_share`` (robust z above 5 [-], 0 … 1), ``kurtosis``
        (excess [-]) and ``kind`` (``"white"``, ``"coloured"`` or
        ``"jumps"``); NaN and None for fewer than 20 values.
    """
    r = np.asarray(residual, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return {
            "sigma": np.nan,
            "rho1": np.nan,
            "tau_s": np.nan,
            "outlier_share": np.nan,
            "kurtosis": np.nan,
            "kind": None,
        }
    r = r - r.mean()
    sd = float(r.std())
    rho = float(np.dot(r[1:], r[:-1]) / np.dot(r, r)) if sd > 0 else 0.0
    tau = float(-dt / np.log(rho)) if 0 < rho < 1 else 0.0
    mad = float(np.median(np.abs(r))) * 1.4826
    out = float(np.mean(np.abs(r) > 5 * mad)) if mad > 0 else 0.0
    kurt = float(np.mean(r**4) / sd**4 - 3) if sd > 0 else 0.0
    kind = "jumps" if out > 0.005 else ("white" if rho < 0.3 else "coloured")
    return {"sigma": sd, "rho1": rho, "tau_s": tau, "outlier_share": out, "kurtosis": kurt, "kind": kind}


def band_power(t: npt.ArrayLike, s: npt.ArrayLike, bands: Sequence[tuple[float, float]] = BANDS) -> dict[str, float]:
    """Integrate the Welch power density of a signal (mean removed) over frequency bands.

    Args:
        t: Sample times [s], regular grid.
        s: The signal, e.g. the acceleration [m/s^2].
        bands: Lower and upper band limits [Hz].

    Returns:
        ``bp_<lo>_<hi>`` per band, in the squared unit of ``s`` (e.g. [m^2/s^4] for an acceleration); NaN for fewer
        than 64 samples or a band with fewer than two frequencies.
    """
    t, s = np.asarray(t, dtype=float), np.asarray(s, dtype=float)
    if len(s) < 64:
        return {f"bp_{lo:g}_{hi:g}": np.nan for lo, hi in bands}
    fs = 1.0 / float(np.median(np.diff(t)))
    f, p = welch(s - s.mean(), fs=fs, nperseg=min(128, len(s)))
    out = {}
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out[f"bp_{lo:g}_{hi:g}"] = float(np.trapezoid(p[m], f[m])) if m.sum() > 1 else np.nan
    return out


def standstill_noise(
    t: npt.ArrayLike, x: npt.ArrayLike, y: npt.ArrayLike, v: npt.ArrayLike, v_max: float = 0.3, min_s: float = 3.0
) -> dict[str, float]:
    """Measure the position scatter while the vehicle stands.

    Args:
        t: Sample times [s].
        x: Longitudinal positions [m].
        y: Lateral positions [m].
        v: Speeds [m/s].
        v_max: Speed below which the vehicle stands [m/s].
        min_s: Minimum duration of a standstill phase [s].

    Returns:
        ``still_sd_x`` and ``still_sd_y``: pooled standard deviations within the phases [m] (NaN without a
        phase), and ``still_s``: their total duration [s].
    """
    t, x, y, v = (np.asarray(a, dtype=float) for a in (t, x, y, v))
    still = np.abs(v) < v_max
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    rx, ry, dur = [], [], 0.0
    for a, b in zip(edges[::2], edges[1::2]):
        if t[b - 1] - t[a] >= min_s:
            rx.append(x[a:b] - x[a:b].mean())
            ry.append(y[a:b] - y[a:b].mean())
            dur += t[b - 1] - t[a]
    if not rx:
        return {"still_sd_x": np.nan, "still_sd_y": np.nan, "still_s": 0.0}
    return {
        "still_sd_x": float(np.concatenate(rx).std()),
        "still_sd_y": float(np.concatenate(ry).std()),
        "still_s": dur,
    }


def kinematic_consistency(
    t: npt.ArrayLike, x: npt.ArrayLike, v: npt.ArrayLike, a: npt.ArrayLike, window_s: float = 5.0
) -> dict[str, float]:
    """Check whether position, speed and acceleration belong to one motion.

    Over non-overlapping windows, the change of the position is compared with the integrated speed and the change
    of the speed with the integrated acceleration (trapezoidal rule).

    Args:
        t: Sample times [s].
        x: Positions [m].
        v: Speeds along ``x`` [m/s].
        a: Accelerations [m/s^2].
        window_s: Window length [s].

    Returns:
        ``drift_x_m`` [m] and ``drift_v_ms`` [m/s]: median absolute drifts after one window; NaN for short tracks.
    """
    t, x, v, a = (np.asarray(s, dtype=float) for s in (t, x, v, a))
    if len(t) < 3:
        return {"drift_x_m": np.nan, "drift_v_ms": np.nan}
    dt = float(np.median(np.diff(t)))
    n = max(int(round(window_s / dt)), 2)
    dx, dv = [], []
    for k in range(0, len(t) - n, n):
        s = slice(k, k + n + 1)
        dx.append(abs((x[k + n] - x[k]) - np.trapezoid(v[s], t[s])))
        dv.append(abs((v[k + n] - v[k]) - np.trapezoid(a[s], t[s])))
    if not dx:
        return {"drift_x_m": np.nan, "drift_v_ms": np.nan}
    return {"drift_x_m": float(np.median(dx)), "drift_v_ms": float(np.median(dv))}


def length_stats(length: npt.ArrayLike, residual: npt.ArrayLike | None = None, jump_m: float = 0.5) -> dict[str, float]:
    """Measure the constancy of the vehicle length and the jumps of the reference point along a track.

    Args:
        length: Vehicle lengths per sample [m]; non-finite values are dropped.
        residual: Position residual (``position_residual``) [m], optional.
        jump_m: Sample-to-sample step of the residual that counts as a jump [m].

    Returns:
        ``length_sd`` and ``length_range`` [m]; with a residual also ``ref_point_jumps`` (count).
    """
    L = np.asarray(length, dtype=float)
    L = L[np.isfinite(L)]
    out = {"length_sd": float(L.std()) if len(L) else np.nan, "length_range": float(np.ptp(L)) if len(L) else np.nan}
    if residual is not None:
        r = np.asarray(residual, dtype=float)
        out["ref_point_jumps"] = int(np.sum(np.abs(np.diff(r)) > jump_m)) if len(r) > 1 else 0
    return out
