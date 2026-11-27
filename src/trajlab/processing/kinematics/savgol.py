# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Smooth one track with a Savitzky-Golay filter and derive speed and acceleration (generic smoothing).

``pos_lon`` [m] runs along the travel direction, ``pos_lat`` [m] to the left. The Montanino & Punzo (2015)
reconstruction, the pipeline default, is in ``processing.kinematics.montanino_punzo``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import savgol_filter

from trajlab import conventions as C
from trajlab.typing import FloatArray


def odd_window(n: float, minimum: int = 5) -> int:
    """Round a window length to an odd number of samples of at least ``minimum``.

    Savitzky-Golay and median filters need an odd window; the processing and the quality measures share this rule.

    Args:
        n: Window length [samples], e.g. ``seconds / dt``.
        minimum: Shortest window [samples].

    Returns:
        ``max(round(n), minimum)``, plus 1 if even.
    """
    n = int(max(round(n), minimum))
    return n if n % 2 else n + 1


def apply_kinematic_smoothing(
    x_pos: FloatArray,
    y_pos: FloatArray,
    timestamps: npt.NDArray[np.datetime64] | FloatArray,
    smooth_window_frames: int | None = None,
    smooth_window_sec: float = 4.0,
    poly_order: int = 2,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Smooth one vehicle's track and derive speed and acceleration (Step 3).

    A Savitzky-Golay filter fits a local polynomial of order ``poly_order``
    over a moving window and evaluates the fitted value and its analytic
    first and second derivatives (generic smoothing; the Montanino & Punzo
    reconstruction is in ``montanino_punzo``). To avoid the
    filter's distortion at the track ends, the positions are first extended
    by one window length at both ends with constant velocity (estimated from
    the first and last 5 samples); the padded part is cut off afterwards.

    Window length: ``smooth_window_frames`` if given (made odd), otherwise
    ``smooth_window_sec`` divided by the median sampling interval, rounded to
    an odd number of at least 5 frames (121 frames for 4 s at 30 Hz).

    Tracks shorter than the window (or with ``window <= poly_order``) are
    not filtered: positions are returned unchanged and speed/acceleration
    come from first differences. Time steps of 0 s are treated as 0.04 s.

    Args:
        x_pos: Longitudinal positions ``pos_lon`` [m], in time order.
        y_pos: Lateral positions ``pos_lat`` [m], same length.
        timestamps: Time stamps (``datetime64`` or seconds as floats), same length.
        smooth_window_frames: Fixed window in frames (made odd); wins over ``smooth_window_sec`` when positive.
        smooth_window_sec: Window [s], used when ``smooth_window_frames`` is None or not positive.
        poly_order: Polynomial order.

    Returns:
        ``(x_smooth, y_smooth, speed_kmh, acc_ms2)``, each of the input length: smoothed longitudinal and lateral
        position [m], speed [km/h] (absolute value of the longitudinal derivative) and longitudinal acceleration
        [m/s^2] (signed, along increasing ``pos_lon``). Tracks with fewer than 2 points return the positions
        unchanged and zero speed and acceleration.
    """
    n_points = len(timestamps)

    if n_points < 2:
        return x_pos, y_pos, np.zeros(n_points), np.zeros(n_points)

    try:
        dt_arr = pd.Series(timestamps).diff().dt.total_seconds().values[1:].copy()
    except AttributeError:
        dt_arr = np.diff(timestamps).astype(float).copy()

    dt_arr[dt_arr == 0] = 0.04
    dt_median = np.median(dt_arr)
    if dt_median == 0 or np.isnan(dt_median):
        dt_median = 0.04

    # Dynamically derive frame window length from time window in seconds and detected sampling rate dt_median
    if smooth_window_frames is not None and smooth_window_frames > 0:
        window = smooth_window_frames if smooth_window_frames % 2 == 1 else smooth_window_frames + 1
    else:
        window_calc = int(np.round(smooth_window_sec / dt_median))
        if window_calc % 2 == 0:
            window_calc += 1
        window = max(5, window_calc)

    if n_points >= window and window > poly_order:
        # Linear constant-velocity boundary padding to eliminate Savitzky-Golay edge distortion
        pad_len = window
        n_sample = min(5, n_points - 1)

        # Initial and final velocity vectors (m/s)
        vx_0 = (x_pos[n_sample] - x_pos[0]) / (n_sample * dt_median) if n_sample > 0 else 0.0
        vx_N = (x_pos[-1] - x_pos[-1 - n_sample]) / (n_sample * dt_median) if n_sample > 0 else 0.0

        vy_0 = (y_pos[n_sample] - y_pos[0]) / (n_sample * dt_median) if n_sample > 0 else 0.0
        vy_N = (y_pos[-1] - y_pos[-1 - n_sample]) / (n_sample * dt_median) if n_sample > 0 else 0.0

        t_pad = np.arange(1, pad_len + 1) * dt_median

        x_pad_past = x_pos[0] - vx_0 * t_pad[::-1]
        x_pad_fut = x_pos[-1] + vx_N * t_pad
        x_padded = np.concatenate([x_pad_past, x_pos, x_pad_fut])

        y_pad_past = y_pos[0] - vy_0 * t_pad[::-1]
        y_pad_fut = y_pos[-1] + vy_N * t_pad
        y_padded = np.concatenate([y_pad_past, y_pos, y_pad_fut])

        # Apply Savitzky-Golay filter on padded series
        x_sm_full = savgol_filter(x_padded, window_length=window, polyorder=poly_order, deriv=0, mode="interp")
        y_sm_full = savgol_filter(y_padded, window_length=window, polyorder=poly_order, deriv=0, mode="interp")

        v_ms_full = savgol_filter(
            x_padded, window_length=window, polyorder=poly_order, deriv=1, delta=dt_median, mode="interp"
        )
        acc_ms2_full = savgol_filter(
            x_padded, window_length=window, polyorder=poly_order, deriv=2, delta=dt_median, mode="interp"
        )

        # Slice inner original range
        x_smooth = x_sm_full[pad_len : pad_len + n_points]
        y_smooth = y_sm_full[pad_len : pad_len + n_points]
        speed_kmh = np.abs(v_ms_full[pad_len : pad_len + n_points]) * C.KMH_PER_MPS
        acc_ms2 = acc_ms2_full[pad_len : pad_len + n_points]
    else:
        x_smooth = x_pos
        y_smooth = y_pos

        v_ms = np.abs(np.diff(x_smooth) / dt_arr)
        v_ms = np.append(v_ms[0], v_ms)

        speed_kmh = v_ms * C.KMH_PER_MPS
        acc_ms2 = np.append(np.diff(v_ms) / dt_arr, 0.0)

    return x_smooth, y_smooth, speed_kmh, acc_ms2
