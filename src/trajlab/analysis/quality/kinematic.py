# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reconstruction quality measures on trajectories and merge time series.

All functions take plain frames with ``id``, ``t`` [s], ``x`` / ``y`` [m] and optionally ``a`` [m/s^2] and return
per-vehicle (or per-merge) tables, so that a reference dataset (e.g. exiD) and a candidate (e.g. I-24) are measured
the same way.

* ``smoothing_residual``: standard deviation of the positions around a local cubic fit over ``window_s`` — an
  estimate of the measurement noise (longitudinal and lateral), the lower bound of the scatter later analyses see.
* ``jerk_stats``: longitudinal jerk (from ``a``) and lateral jerk (third derivative of a smoothed ``y``); shares of
  implausible values.
* ``joint_jumps``: jump of the lateral speed and of the acceleration at stitching joints relative to their
  surroundings.
* ``lateral_zero_crossings``: number of sign changes of the smoothed lateral speed (waviness) within a window.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import savgol_filter

from trajlab import conventions as C
from trajlab.typing import FloatArray

#: Implausible magnitudes (passenger cars): |longitudinal jerk|, |lateral jerk| [m/s^3], |acceleration| [m/s^2].
JERK_LON_MAX = 10.0
JERK_LAT_MAX = 5.0
ACC_MAX = 8.0


def _rate(t: FloatArray) -> float:
    """Estimate the sampling rate of a track.

    Args:
        t: Sample times [s].

    Returns:
        The sampling rate [Hz] from the median step; NaN without a positive step.
    """
    d = np.diff(t)
    return 1.0 / float(np.median(d)) if len(d) and np.median(d) > 0 else np.nan


def _odd_floor(n: float) -> int:
    """Turn a window length in samples into an odd integer of at least 5.

    Args:
        n: Window length in samples (truncated to an integer).

    Returns:
        ``max(int(n), 5)``, plus 1 if even.
    """
    n = int(max(n, 5))
    return n if n % 2 else n + 1


def smoothing_residual(df: pd.DataFrame, window_s: float = 1.0) -> pd.DataFrame:
    """Estimate the measurement noise per vehicle as the scatter around a local cubic fit.

    Args:
        df: Trajectories with ``id``, ``t`` [s], ``x`` and ``y`` [m].
        window_s: Length of the Savitzky-Golay window [s].

    Returns:
        One row per vehicle long enough for the window: ``id``, ``n`` (samples), ``resid_x_m`` and ``resid_y_m``
        (standard deviations of ``x`` and ``y`` around the fit [m]).
    """
    rows = []
    for vid, g in df.groupby(C.ID, sort=False):
        t = g["t"].to_numpy(dtype=float)
        rate = _rate(t)
        n = _odd_floor(window_s * rate) if np.isfinite(rate) else 0
        if len(t) < n + 2 or not n:
            continue
        rx = g["x"].to_numpy() - savgol_filter(g["x"].to_numpy(dtype=float), n, 3)
        ry = g["y"].to_numpy() - savgol_filter(g["y"].to_numpy(dtype=float), n, 3)
        rows.append({C.ID: vid, "n": len(t), "resid_x_m": float(np.std(rx)), "resid_y_m": float(np.std(ry))})
    return pd.DataFrame(rows)


def jerk_stats(df: pd.DataFrame, smooth_s: float = 1.0) -> pd.DataFrame:
    """Compute jerk percentiles and the shares of implausible samples per vehicle.

    The longitudinal jerk is the derivative of ``a``; the lateral jerk the third derivative of ``y`` smoothed by a
    cubic Savitzky-Golay filter over ``smooth_s``.

    Args:
        df: Trajectories with ``id``, ``t`` [s], ``y`` [m] and optionally ``a`` [m/s^2].
        smooth_s: Length of the smoothing window [s].

    Returns:
        One row per vehicle with at least 10 samples: ``id``, ``n``; with ``a`` also ``jerk_lon_p50``,
        ``jerk_lon_p95`` [m/s^3], ``share_jerk_lon_implausible`` and ``share_acc_implausible``
        (``JERK_LON_MAX``, ``ACC_MAX``); when long enough for the window ``jerk_lat_p50``, ``jerk_lat_p95``
        [m/s^3] and ``share_jerk_lat_implausible`` (``JERK_LAT_MAX``). Shares are [-], 0 … 1.
    """
    rows = []
    for vid, g in df.groupby(C.ID, sort=False):
        t = g["t"].to_numpy(dtype=float)
        if len(t) < 10:
            continue
        rate = _rate(t)
        rec = {C.ID: vid, "n": len(t)}
        if "a" in g:
            a = g["a"].to_numpy(dtype=float)
            j = np.gradient(a, t)
            rec.update(
                jerk_lon_p50=float(np.nanmedian(np.abs(j))),
                jerk_lon_p95=float(np.nanquantile(np.abs(j), 0.95)),
                share_jerk_lon_implausible=float(np.mean(np.abs(j) > JERK_LON_MAX)),
                share_acc_implausible=float(np.mean(np.abs(a) > ACC_MAX)),
            )
        n = _odd_floor(smooth_s * rate)
        if len(t) > n + 2:
            y = savgol_filter(g["y"].to_numpy(dtype=float), n, 3)
            jl = np.gradient(np.gradient(np.gradient(y, t), t), t)
            rec.update(
                jerk_lat_p50=float(np.median(np.abs(jl))),
                jerk_lat_p95=float(np.quantile(np.abs(jl), 0.95)),
                share_jerk_lat_implausible=float(np.mean(np.abs(jl) > JERK_LAT_MAX)),
            )
        rows.append(rec)
    return pd.DataFrame(rows)


def joint_jumps(
    df: pd.DataFrame,
    joint_col: str = "stitch_joint",
    near_s: float = 0.5,
    ring_s: Sequence[float] = (1.0, 3.0),
) -> pd.DataFrame:
    """Measure the step a stitching joint adds on top of the vehicle's own motion.

    Per joint, the peak |lateral speed| (from 0.2-s differences) and the peak |a| within ``near_s`` of the joint
    minus their medians in the ring ``ring_s`` away on both sides.

    Args:
        df: Trajectories with ``id``, ``t`` [s], ``y`` [m], the joint flag and optionally ``a`` [m/s^2].
        joint_col: Boolean column marking the first sample after a joint.
        near_s: Half-width of the window around the joint [s].
        ring_s: Inner and outer distance of the reference ring [s].

    Returns:
        One row per joint with a usable ring: ``id``, ``t_joint`` [s], ``vlat_jump`` [m/s] and, with ``a``,
        ``acc_jump`` [m/s^2].
    """
    rows = []
    for vid, g in df.groupby(C.ID, sort=False):
        if joint_col not in g or not g[joint_col].fillna(False).astype(bool).any():
            continue
        t = g["t"].to_numpy(dtype=float)
        y = g["y"].to_numpy(dtype=float)
        k = max(int(round(0.2 * _rate(t))), 1)
        if len(t) <= k:
            continue
        vy = np.abs((y[k:] - y[:-k]) / (t[k:] - t[:-k]))
        tv = (t[k:] + t[:-k]) / 2
        a = np.abs(g["a"].to_numpy(dtype=float)) if "a" in g else None
        for tj in t[g[joint_col].fillna(False).astype(bool).to_numpy()]:
            near = np.abs(tv - tj) <= near_s
            ring = (np.abs(tv - tj) >= ring_s[0]) & (np.abs(tv - tj) <= ring_s[1])
            if not near.any() or ring.sum() < 5:
                continue
            rec = {C.ID: vid, "t_joint": tj, "vlat_jump": float(np.max(vy[near]) - np.median(vy[ring]))}
            if a is not None:
                na = np.abs(t - tj) <= near_s
                ra = (np.abs(t - tj) >= ring_s[0]) & (np.abs(t - tj) <= ring_s[1])
                rec["acc_jump"] = float(np.max(a[na]) - np.median(a[ra])) if na.any() and ra.any() else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def lateral_zero_crossings(t: npt.ArrayLike, y: npt.ArrayLike, smooth_s: float = 1.0, min_speed: float = 0.05) -> int:
    """Count the sign changes of the smoothed lateral speed, a measure of the waviness of a lateral course.

    Args:
        t: Sample times [s].
        y: Lateral positions [m].
        smooth_s: Length of the cubic Savitzky-Golay window [s].
        min_speed: Only speeds with a magnitude above this count [m/s].

    Returns:
        The number of sign changes; 0 for fewer than 10 samples or a track shorter than the window.
    """
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    if len(t) < 10:
        return 0
    n = _odd_floor(smooth_s * _rate(t))
    if len(t) <= n:
        return 0
    v = np.gradient(savgol_filter(y, n, 3), t)
    s = np.sign(v[np.abs(v) > min_speed])
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
