# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reconstruct longitudinal trajectories with strategies next to the Montanino & Punzo (2015) chain.

The Montanino & Punzo chain (``montanino_punzo``) is unchanged and stays the default.

All strategies work like ``montanino_punzo.mp_track_kinematics``: the native positions are averaged onto the 10-Hz
grid (``mp_bin_to_grid``), reconstructed there, and position, speed and acceleration are returned on the grid.

* ``hampel``: robust pre-processing; samples whose deviation from the running median exceeds ``k`` robust standard
  deviations (MAD) are replaced by the running median (Hampel identifier; Pearson 2002).
* ``kalman_rts``: Kalman filter with a constant-acceleration model driven by white jerk (process noise spectral
  density ``q`` in m2/s5) and the Rauch-Tung-Striebel smoother (Rauch, Tung & Striebel 1965). The measurement noise
  is white (``sigma_white``) plus, optionally, a first-order autoregressive (coloured) component (``sigma_ar``,
  ``tau_ar``) carried as an extra state, so that slowly wandering position errors are not taken for motion.
* ``tv_smooth``: least squares with an L1 penalty on the third (``order=3``: piecewise constant acceleration) or
  fourth difference (``order=4``: piecewise linear acceleration) of the position, solved by iteratively reweighted
  least squares; it keeps sharp braking onsets that a low-pass filter smears (total-variation regularisation;
  Rudin, Osher & Fatemi 1992; Chartrand 2011 for differentiation).
* ``reconstruct_grid``: one entry point for ``mp`` (Montanino & Punzo), ``rts`` and ``tv`` on a 10-Hz position
  series, returning (x, v, a).

Parameters of ``rts`` / ``tv`` are chosen per dataset only by the synthetic recovery test
(``analysis.quality.recovery``) with the measured noise model (rule fixed before the evaluation).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from trajlab import conventions as C
from trajlab.typing import FloatArray, TrackFrame

if TYPE_CHECKING:
    from trajlab.processing.kinematics.montanino_punzo import TrackKinematics


def hampel(
    x: npt.ArrayLike, window: int = 11, k: float = 4.0, detrend: bool = True
) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Replace outliers by the running median (Hampel identifier).

    With ``detrend`` the values of each window are taken relative to their least-squares linear trend (slope through
    the window centre) before the median and the MAD, so that a moving vehicle is not flagged.

    Args:
        x: Signal (e.g. positions [m]).
        window: Window length [samples] (odd); signals shorter than it are returned unchanged.
        k: Threshold in robust standard deviations (1.4826 * MAD, at least 1e-6).
        detrend: Remove the local linear trend before the median.

    Returns:
        ``(x_clean, flagged)``: the cleaned signal and the mask of the replaced samples.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    h = window // 2
    if n < window:
        return x.copy(), np.zeros(n, bool)
    pad = np.pad(x, h, mode="edge")
    idx = np.arange(n)[:, None] + np.arange(window)[None, :]
    W = pad[idx]
    if detrend:
        tt = np.arange(window) - h
        slope = (W * tt).sum(axis=1) / (tt**2).sum()
        W = W - slope[:, None] * tt[None, :]
    med = np.median(W, axis=1)
    mad = 1.4826 * np.median(np.abs(W - med[:, None]), axis=1)
    flagged = np.abs(x - med) > k * np.maximum(mad, 1e-6)
    out = x.copy()
    out[flagged] = med[flagged]
    return out, flagged


def kalman_rts(
    z: npt.ArrayLike, dt: float, q: float, sigma_white: float, sigma_ar: float = 0.0, tau_ar: float = 0.0
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Smooth positions with a constant-acceleration Kalman filter and the Rauch-Tung-Striebel smoother.

    See the module docstring for the model.

    Args:
        z: Positions [m] on a regular grid.
        dt: Grid step [s].
        q: Spectral density of the white jerk [m^2/s^5].
        sigma_white: Standard deviation of the white measurement noise [m] (at least 1e-4).
        sigma_ar: Standard deviation of the AR(1) measurement noise [m]; 0 disables it.
        tau_ar: Correlation time of the AR(1) noise [s]; 0 disables it.

    Returns:
        ``(x, v, a)``: smoothed position [m], speed [m/s] and acceleration [m/s^2].
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    ar = sigma_ar > 0 and tau_ar > 0
    F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Q = q * np.array(
        [[dt**5 / 20, dt**4 / 8, dt**3 / 6], [dt**4 / 8, dt**3 / 3, dt**2 / 2], [dt**3 / 6, dt**2 / 2, dt]]
    )
    H = np.array([[1.0, 0.0, 0.0]])
    if ar:
        phi = np.exp(-dt / tau_ar)
        F = np.block([[F, np.zeros((3, 1))], [np.zeros((1, 3)), np.array([[phi]])]])
        Q = np.block([[Q, np.zeros((3, 1))], [np.zeros((1, 3)), np.array([[sigma_ar**2 * (1 - phi**2)]])]])
        H = np.array([[1.0, 0.0, 0.0, 1.0]])
    m = F.shape[0]
    R = max(sigma_white, 1e-4) ** 2
    v0 = (z[min(5, n - 1)] - z[0]) / (min(5, n - 1) * dt) if n > 1 else 0.0
    x = np.zeros(m)
    x[0], x[1] = z[0], v0
    P = np.diag([R + (sigma_ar**2 if ar else 0.0), 4.0, 4.0] + ([sigma_ar**2] if ar else []))
    xf, Pf, xp, Pp = np.zeros((n, m)), np.zeros((n, m, m)), np.zeros((n, m)), np.zeros((n, m, m))
    for k in range(n):
        if k:
            x = F @ x
            P = F @ P @ F.T + Q
        xp[k], Pp[k] = x, P
        S = float((H @ P @ H.T)[0, 0]) + R
        K = (P @ H.T) / S
        x = x + (K * (z[k] - float((H @ x)[0]))).ravel()
        P = (np.eye(m) - K @ H) @ P
        xf[k], Pf[k] = x, P
    xs = xf.copy()
    Ps = Pf.copy()
    for k in range(n - 2, -1, -1):
        C = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return xs[:, 0], xs[:, 1], xs[:, 2]


def _diff_matrix(n: int, order: int) -> Any:  # Any: scipy sparse CSR matrix (untyped)
    """Return the sparse ``(n - order) x n`` matrix of the ``order``-th forward difference."""
    D = sparse.eye(n, format="csr")
    for _ in range(order):
        D = (D[1:] - D[:-1]).tocsr()
    return D


def tv_smooth(
    z: npt.ArrayLike, dt: float, lam: float, order: int = 3, iterations: int = 30, eps: float = 1e-4
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Smooth positions with an L1 penalty on a higher difference (total variation, IRLS).

    Minimises ``||z - x||^2 + lam * sum |D^order x| / dt^(order - 1)`` by iteratively reweighted least squares
    (weights ``1 / max(|D x|, eps)``; stops when the positions change by less than 1e-6 m).

    Args:
        z: Positions [m] on a regular grid; tracks of at most ``order + 2`` samples are not smoothed.
        dt: Grid step [s].
        lam: Penalty weight.
        order: Difference order: 3 (piecewise constant acceleration) or 4 (piecewise linear acceleration).
        iterations: Maximum number of IRLS iterations.
        eps: Lower bound of ``|D x|`` in the weights.

    Returns:
        ``(x, v, a)``: smoothed position [m] and speed [m/s] and acceleration [m/s^2] by centred differences
        (``np.gradient``).
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    if n <= order + 2:
        x = z.copy()
    else:
        D = _diff_matrix(n, order) / dt ** (order - 1)
        I = sparse.eye(n, format="csr")  # noqa: E741
        x = z.copy()
        for _ in range(iterations):
            w = 1.0 / np.maximum(np.abs(D @ x), eps)
            A = I + lam * (D.T @ sparse.diags(w) @ D)
            x_new = spsolve(A.tocsc(), z)
            if np.max(np.abs(x_new - x)) < 1e-6:
                x = x_new
                break
            x = x_new
    v = np.gradient(x, dt)
    a = np.gradient(v, dt)
    return x, v, a


def reconstruct_grid(
    x: npt.ArrayLike,
    method: Literal["mp", "rts", "tv"],
    dt: float = 0.1,
    **params: Any,  # Any: method-specific keyword arguments
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Reconstruct position, speed and acceleration on the 10-Hz grid with one of the strategies.

    Args:
        x: Positions [m] on the grid.
        method: ``"mp"`` (Montanino & Punzo 2015 with the pipeline defaults or ``params``), ``"rts"`` (``q``,
            ``sigma_white``, optional ``sigma_ar`` / ``tau_ar``, ``hampel_k``) or ``"tv"`` (``lam``, ``order``,
            ``hampel_k``).
        dt: Grid step [s].
        **params: Parameters of the method; ``hampel_k`` (rts, tv) applies the Hampel identifier (11 samples) first.

    Returns:
        ``(x, v, a)``: position [m], speed [m/s] and acceleration [m/s^2], centred on the grid points.

    Raises:
        ValueError: If ``method`` is unknown.
    """
    x = np.asarray(x, dtype=float)
    if method == "mp":
        # the "mp" params of a reconstruction spec use the flat keyword names of the former mp_reconstruct_vehicle
        from trajlab.processing.kinematics.montanino_punzo import _mp_reconstruct_vehicle_flat

        rec = _mp_reconstruct_vehicle_flat(x, dt, **params)
        t = np.arange(len(x)) * dt
        v = np.interp(t, t[1:] - dt / 2, rec.v[1:])
        a = np.interp(t, t[2:] - dt, rec.a[2:])
        return rec.x, v, a
    hk = params.pop("hampel_k", None)
    if hk:
        x, _ = hampel(x, window=11, k=hk)
    if method == "rts":
        return kalman_rts(x, dt, **params)
    if method == "tv":
        return tv_smooth(x, dt, **params)
    raise ValueError(f"unknown method {method}")


def _params_for_speed(spec: Mapping[str, Any], v_median: float) -> dict[str, Any]:  # Any: spec values
    """Return the reconstruction parameters for a median speed ``v_median`` [m/s].

    ``spec["params"]``, or the first entry of ``spec["params_by_speed"]`` whose upper bound exceeds ``v_median``
    (the last entry if none does).
    """
    by = spec.get("params_by_speed")
    if not by:
        return dict(spec.get("params", {}))
    for upper, params in by:
        if upper is None or v_median < float(upper):
            return dict(params)
    return dict(by[-1][1])


def validate_reconstruction_spec(spec: Mapping[str, Any]) -> None:  # Any: spec values
    """Check a ``kinematics.reconstruction`` spec.

    Besides ``method`` and ``params`` / ``params_by_speed`` the spec must name the speed bands in which the
    reconstruction passed the counter-check (``admissible_v_bands``: list of ``[lo, hi)`` in m/s, ``hi`` may be
    None) and the track-edge exclusion that every downstream measure has to apply (``edge_s`` [s]; the start-up
    transient of the reconstruction at track ends).

    Args:
        spec: The ``kinematics.reconstruction`` mapping.

    Raises:
        ValueError: If a mandatory key is missing, ``edge_s`` is not a number >= 0 or a speed band is invalid.
    """
    missing = [k for k in ("method", "admissible_v_bands", "edge_s") if k not in spec]
    if missing:
        raise ValueError(
            f"kinematics.reconstruction needs {missing} (admissible speed bands and edge exclusion are mandatory)"
        )
    if "params" not in spec and "params_by_speed" not in spec:
        raise ValueError("kinematics.reconstruction needs 'params' or 'params_by_speed'")
    if not (isinstance(spec["edge_s"], (int, float)) and spec["edge_s"] >= 0):
        raise ValueError(f"kinematics.reconstruction edge_s must be a number >= 0, got {spec['edge_s']!r}")
    for band in spec["admissible_v_bands"]:
        if len(band) != 2 or (band[1] is not None and band[1] <= band[0]):
            raise ValueError(f"kinematics.reconstruction admissible_v_bands: invalid band {band!r}")


def compute_reconstruction_flags(frame: TrackFrame, spec: Mapping[str, Any]) -> TrackFrame:  # Any: spec values
    """Add the flags ``recon_admissible`` and ``recon_edge`` of a reconstruction spec.

    Rows are kept; confirmatory evaluations use admissible rows outside the edges only.

    Args:
        frame: Samples with ``id``, ``datum`` and ``speed`` [km/h].
        spec: Validated ``kinematics.reconstruction`` spec (``admissible_v_bands`` [m/s], ``edge_s`` [s]).

    Returns:
        A copy of ``frame`` with ``recon_admissible`` (the vehicle's median speed lies in one of the bands) and
        ``recon_edge`` (the row lies within ``edge_s`` of its track's first or last sample).
    """
    vid = frame[C.ID].astype(str)
    v = frame.groupby(vid)[C.SPEED].transform("median") / C.KMH_PER_MPS
    ok = pd.Series(False, index=frame.index)
    for lo, hi in spec["admissible_v_bands"]:
        ok |= (v >= lo) & (v < (hi if hi is not None else np.inf))
    t = pd.to_datetime(frame[C.TIME])
    t0, t1 = t.groupby(vid).transform("min"), t.groupby(vid).transform("max")
    edge = pd.Timedelta(seconds=float(spec["edge_s"]))
    out = frame.copy()
    out[C.RECON_ADMISSIBLE] = ok.to_numpy()
    out[C.RECON_EDGE] = ((t - t0 < edge) | (t1 - t < edge)).to_numpy()
    return out


def track_kinematics(
    times_ns: npt.NDArray[np.int64],
    x: FloatArray,
    spec: Mapping[str, Any],  # Any: spec values
    rate_hz: float = 10.0,
) -> TrackKinematics | None:
    """Reconstruct one track like ``montanino_punzo.mp_track_kinematics``, but with the strategy ``spec``.

    The native positions are averaged onto the grid, reconstructed there, and mapped back to the native time
    stamps (monotone cubic interpolation; linear extrapolation with the end speeds outside the grid).

    Args:
        times_ns: Sample times [ns].
        x: Longitudinal positions [m].
        spec: ``{"method": "tv" | "rts", "params": {...}}`` or with ``"params_by_speed"`` (chosen by the median
            grid speed [m/s]).
        rate_hz: Grid rate [Hz].

    Returns:
        A ``TrackKinematics`` (no reconstruction counters, ``reconstructed`` all False), or None for tracks shorter
        than 2 s on the grid.
    """
    from scipy.interpolate import PchipInterpolator

    from trajlab.processing.kinematics.montanino_punzo import TrackKinematics, mp_bin_to_grid

    grid_ns, x_grid = mp_bin_to_grid(times_ns, x, rate_hz)
    if len(grid_ns) < int(2 * rate_hz):
        return None
    dt = 1.0 / rate_hz
    v_med = float(np.median(np.diff(x_grid))) / dt
    xs, v, a = reconstruct_grid(x_grid, spec["method"], dt, **_params_for_speed(spec, v_med))
    t_grid = (grid_ns - grid_ns[0]) / C.NS_PER_S
    t_nat = (times_ns - grid_ns[0]) / C.NS_PER_S
    t_in = np.clip(t_nat, 0.0, t_grid[-1])
    pos = PchipInterpolator(t_grid, xs)(t_in)
    before, beyond = t_nat < 0, t_nat > t_grid[-1]
    pos[before] = xs[0] + v[0] * t_nat[before]
    pos[beyond] = xs[-1] + v[-1] * (t_nat[beyond] - t_grid[-1])
    flags = np.zeros(len(grid_ns), bool)
    return TrackKinematics(pos_lon=pos, speed_mps=PchipInterpolator(t_grid, v)(t_in), acceleration=PchipInterpolator(t_grid, a)(t_in),  # noqa: E501
                           reconstructed=np.zeros(len(times_ns), bool), counters={}, grid_ns=grid_ns, grid_pos_lon=xs,
                           grid_speed_mps=v, grid_acceleration=a, grid_reconstructed=flags)  # fmt: skip


reconstruction_flags = compute_reconstruction_flags  # alias for code that predates the rename; not public
