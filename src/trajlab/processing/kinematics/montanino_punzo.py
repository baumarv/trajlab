# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reconstruct longitudinal trajectories with the multistep method of Montanino & Punzo (Step 3 ``montanino_punzo``).

The method is from Montanino, M., & Punzo, V. (2013). Making NGSIM data
usable for studies on traffic flow theory: Multistep method for vehicle
trajectory reconstruction. Transportation Research Record, 2390, 99-111,
https://doi.org/10.3141/2390-11. Section and equation numbers below refer to
its extended version, whose Step 3 adds the platoon consistency constraints:
Montanino, M., & Punzo, V. (2015). Trajectory data reconstruction and
simulation-based validation against macroscopic traffic patterns.
Transportation Research Part B, 80, 82-106 (Section 2),
https://doi.org/10.1016/j.trb.2015.06.010.

The method works on the longitudinal position only, sampled every
``dt = 0.1 s``. Speeds and accelerations are backward differences (Eq. 1):
``v(t) = (x(t) - x(t-1)) / dt`` and ``a(t) = (v(t) - v(t-1)) / dt``.

1. ``mp_remove_outliers`` (Sec. 2.1): positions whose acceleration proxy
   exceeds +5 / -8 m/s^2 are replaced by a natural cubic spline through
   10 reference points before and 10 after (1 s each). Working on positions
   keeps the distance travelled.
2. ``mp_lowpass_speed`` (Sec. 2.2): Butterworth low-pass (order 1) on the
   speed profile. The paper uses a 1 Hz cut-off; the default here is 0.5 Hz
   (at 1 Hz many 1 s windows of drone data keep more than one jerk sign
   inversion), as in ``MontaninoPunzoConfig``.
3. ``mp_find_reconstruction_window`` + ``mp_reconstruct_window``
   (Sec. 2.3.2): where ``a(t*)`` leaves [-3, 2] m/s^2, the window end ``k*``
   is found from the compatibility cone (Eq. 2), and the speeds in the
   window are replaced by a 5th-degree polynomial that minimises the
   largest acceleration subject to the constraints of Eq. 3. If no feasible
   polynomial exists, the window is enlarged to the next compatible end.
4. Step 2's filter again (Sec. 2.4).

``reconstruct_vehicle`` runs the four steps for one vehicle and ``reconstruct_track`` a native
track on the 10 Hz grid, both with the parameters of a ``MontaninoPunzoConfig``.

Array conventions used throughout: ``x[i]`` is the position at
``t_i = t_0 + i * dt``; ``v[i]`` (``i >= 1``) is the mean speed between
``t_{i-1}`` and ``t_i``; ``a[i]`` (``i >= 2``) is the acceleration proxy
between ``v[i-1]`` and ``v[i]``. ``v[0]``, ``a[0]`` and ``a[1]`` are NaN.

Deviations from the paper are marked "DEVIATION" in the comments and listed
in the docstrings.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import linprog, minimize
from scipy.signal import butter, filtfilt, sosfilt, sosfiltfilt

from trajlab import conventions as C
from trajlab.reconstruction_params import MontaninoPunzoConfig
from trajlab.typing import FloatArray

logger = logging.getLogger(__name__)


# =============================================================================
# Eq. 1
# =============================================================================
def mp_speed_acceleration(x: npt.ArrayLike, dt: float) -> tuple[FloatArray, FloatArray]:
    """Return the backward-difference speed and acceleration proxy (Eq. 1).

    Args:
        x: Positions [m] at constant spacing ``dt``.
        dt: Sampling interval [s].

    Returns:
        ``(v, a)``: arrays of the length of ``x`` [m/s], [m/s^2]; ``v[0]``, ``a[0]`` and ``a[1]`` are NaN.
    """
    x = np.asarray(x, dtype=float)
    v = np.full(len(x), np.nan)
    a = np.full(len(x), np.nan)
    if len(x) >= 2:
        v[1:] = np.diff(x) / dt
    if len(x) >= 3:
        a[2:] = np.diff(v[1:]) / dt
    return v, a


def _positions_from_speed(x0: float, v: FloatArray, dt: float) -> FloatArray:
    """Return positions [m] from a start position and the speeds ``v[1:]`` [m/s] (inverse of Eq. 1)."""
    x = np.empty(len(v))
    x[0] = x0
    x[1:] = x0 + dt * np.cumsum(v[1:])
    return x


def _runs(mask: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Return the start and end index (inclusive) of each run of True values."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    changes = np.diff(padded)
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1))


# =============================================================================
# Step 1: outliers removal (Sec. 2.1)
# =============================================================================
def mp_remove_outliers(
    x: npt.ArrayLike,
    dt: float = 0.1,
    accel_max: float = 5.0,
    decel_min: float = -8.0,
    n_reference: int = 10,
    max_iterations: int = 10,
) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Replace positions that cause extreme accelerations (Step 1, Sec. 2.1).

    Samples with ``a > accel_max`` or ``a < decel_min`` are outliers. Each run
    of outliers is replaced on the *positions* by a natural cubic spline
    through ``n_reference`` positions before and after the run (1 s each at
    10 Hz); the reference positions themselves are kept, so the distance
    travelled between them is unchanged. As in the paper, no constraint is
    imposed on the replacement, so physical accelerations are not guaranteed
    here. The search is repeated (up to ``max_iterations``) because a
    replacement can move an outlier to a neighbouring sample.

    For an outlier run on ``a[i0..i1]`` the positions ``x[i0-1 .. i1-1]`` are
    replaced: they are the positions shared by all accelerations of the run
    (``a[i]`` uses ``x[i-2..i]``). DEVIATION: the paper does not specify which
    positions belong to an outlier run; at the track ends fewer than
    ``n_reference`` points are used if not available (at least 2), and runs
    touching the first or last position are left as they are.

    Args:
        x: Positions [m] at constant spacing ``dt``.
        dt: Sampling interval [s].
        accel_max: Acceleration threshold [m/s^2].
        decel_min: Deceleration threshold [m/s^2] (negative).
        n_reference: Reference points on each side.
        max_iterations: Maximum number of detect-and-replace passes.

    Returns:
        ``(x_new, changed)``: the corrected positions [m] and a boolean mask of the replaced positions.
    """
    x = np.asarray(x, dtype=float).copy()
    n = len(x)
    changed = np.zeros(n, dtype=bool)
    t = np.arange(n) * dt
    for _ in range(max_iterations):
        _, a = mp_speed_acceleration(x, dt)
        outlier = (a > accel_max) | (a < decel_min)
        replaced_any = False
        for i0, i1 in _runs(np.nan_to_num(outlier, nan=0).astype(bool)):
            lo, hi = max(i0 - 1, 1), min(i1 - 1, n - 2)  # never move the track ends
            if hi < lo:
                lo = hi = min(max(i0 - 1, 1), n - 2)
            before = np.arange(max(0, lo - n_reference), lo)
            after = np.arange(hi + 1, min(n, hi + 1 + n_reference))
            if len(before) < 2 or len(after) < 2:
                continue
            ref = np.concatenate([before, after])
            spline = CubicSpline(t[ref], x[ref], bc_type="natural")
            x[lo : hi + 1] = spline(t[lo : hi + 1])
            changed[lo : hi + 1] = True
            replaced_any = True
        if not replaced_any:
            break
    return x, changed


# =============================================================================
# Steps 2 and 4: low-pass filter on the speed (Sec. 2.2, 2.4)
# =============================================================================
def mp_lowpass_speed(
    v: npt.ArrayLike,
    fs_hz: float = 10.0,
    cutoff_hz: float = 0.5,
    order: int = 1,
    zero_phase: bool = True,
    padlen_s: float | None = None,
    edge_method: Literal["pad", "gust"] = "pad",
) -> FloatArray:
    """Low-pass filter the speed profile with a Butterworth filter (Steps 2 and 4).

    The paper uses a Butterworth filter of order 1 with a 1 Hz cut-off and
    notes that it does not alter the integral of the signal (the distance
    travelled), which is why it is applied to the speed. DEVIATION: the
    default cut-off is 0.5 Hz (see above), as in
    ``MontaninoPunzoConfig``; pass ``cutoff_hz=1.0`` for the paper value.

    DEVIATION / AMBIGUITY: the paper does not say whether the filter is
    causal or zero-phase. ``zero_phase=True`` (default) applies it forwards
    and backwards (``scipy.signal.sosfiltfilt``): no time lag, but the
    magnitude response is applied twice (squared), i.e. the effective cut-off
    is lower than ``cutoff_hz``. ``zero_phase=False`` applies it once (causal, with a
    time lag).

    The sum of the filtered speeds equals the sum of the input speeds (see
    the DEVIATION note in the code), so the distance travelled is kept.

    Args:
        v: Speeds [m/s] at rate ``fs_hz``; NaN entries are filled by linear interpolation (constant beyond the
            ends) before filtering.
        fs_hz: Sampling rate [Hz].
        cutoff_hz: Cut-off frequency [Hz] (paper: 1.0; default 0.5).
        order: Filter order.
        zero_phase: Zero-phase (True) or causal (False) filtering.
        padlen_s: Zero-phase ``"pad"`` only: odd extension at both ends [s]. None uses
            ``3 * (2 * n_sections + 1)`` samples (at most the track length - 1).
        edge_method: Zero-phase only: ``"pad"`` (odd extension, ``sosfiltfilt``) or ``"gust"`` (Gustafsson's
            initial conditions, ``filtfilt(method="gust")``: no extension pivoting on the noisy end sample).

    Returns:
        The filtered speeds [m/s] (same length; NaN where the input was NaN; a copy of the input with fewer than 2
        valid values).
    """
    v = np.asarray(v, dtype=float)
    valid = ~np.isnan(v)
    if valid.sum() < 2:
        return v.copy()
    filled = v.copy()
    idx = np.flatnonzero(valid)
    filled[~valid] = np.interp(np.flatnonzero(~valid), idx, v[valid])
    sos = butter(order, cutoff_hz, btype="low", fs=fs_hz, output="sos")
    if zero_phase and edge_method == "gust":
        b, a = butter(order, cutoff_hz, btype="low", fs=fs_hz)
        out = filtfilt(b, a, filled, method="gust")
    elif zero_phase:
        n_pad = 3 * (2 * len(sos) + 1) if padlen_s is None else int(round(padlen_s * fs_hz))
        padlen = min(n_pad, len(filled) - 1)
        out = sosfiltfilt(sos, filled, padlen=padlen)
    else:
        # Initialise at the first value to avoid a start-up transient.
        out = sosfilt(sos, filled - filled[0]) + filled[0]
    # DEVIATION: the paper relies on the filter not altering the integral of
    # the signal (distance travelled). That holds for an infinitely long
    # signal; on a finite track the filter's start-up and end effects shift
    # the total slightly (cm). The residual is spread evenly over the
    # samples so that the distance travelled is kept exactly.
    out += (filled.sum() - out.sum()) / len(out)
    out[~valid] = np.nan
    return out


# =============================================================================
# Step 3: constrained local reconstruction (Sec. 2.3.2)
# =============================================================================
def _in_cone(v_from: float, v_to: float, steps: int, dt: float, a_min: float, a_max: float) -> bool:
    """Return whether ``v_to`` lies in the compatibility cone of ``v_from`` after ``steps`` samples of ``dt``."""
    slope = (v_to - v_from) / (dt * steps)
    return a_min <= slope <= a_max


def mp_find_reconstruction_window(
    v: FloatArray,
    t_star: int,
    dt: float = 0.1,
    a_min: float = -3.0,
    a_max: float = 2.0,
    c: int = 5,
    start_j: int = 1,
    spacing_ok: npt.NDArray[np.bool_] | None = None,
    max_j: int | None = None,
) -> int | None:
    """Find the end of the reconstruction window (Eq. 2).

    Returns the smallest ``j >= start_j`` such that

    * (c) ``v[t*+j]`` lies in the compatibility cone drawn from
      ``v[t*-1]``: ``a_min <= (v[t*+j] - v[t*-1]) / (dt (j+1)) <= a_max``;
    * (d) each of the ``c`` following speeds lies in the cone drawn from
      ``v[t*+j]``: ``a_min <= (v[t*+j+m] - v[t*+j]) / (dt m) <= a_max`` for
      ``m = 1..c``;
    * (e) the spacing to the leader is at least ``h_min`` for
      ``k = j..j+c`` (passed in as ``spacing_ok``; platoon post-pass).

    DEVIATION / AMBIGUITY: Eq. 2 as printed averages ``a`` from ``t*+1`` and
    divides by ``B - A``; we follow the prose and Fig. 6a of the paper,
    which draw the first cone from ``v(t*-1)`` and require *each* of the
    ``c`` following speeds to lie in the cone from ``v(t*+j)``. Near the end
    of the track fewer than ``c`` look-ahead values are used, but at least
    one sample after the window end must exist (for constraint 3h).

    Args:
        v: Speeds (Eq. 1) [m/s].
        t_star: Index of the first acceleration outside ``[a_min, a_max]``.
        dt: Sampling interval [s].
        a_min: Lower bound of the acceleration proxy [m/s^2] (paper: -3).
        a_max: Upper bound of the acceleration proxy [m/s^2] (paper: 2).
        c: Number of look-ahead samples (paper: 5).
        start_j: Smallest ``j`` to consider (to enlarge a window).
        spacing_ok: Boolean array, True where the spacing to the leader is at least ``h_min``; None without a
            platoon constraint.
        max_j: Largest ``j`` to consider (the caller rejects longer windows anyway); None searches to the end of
            the track. Bounding it keeps the search O(max_j) instead of O(track length) per violation.

    Returns:
        ``k*`` (offset from ``t_star``) or None if no compatible end exists.
    """
    n = len(v)
    stop = n - t_star - 1 if max_j is None else min(n - t_star - 1, max_j + 1)
    for j in range(max(1, start_j), stop):
        end = t_star + j
        if not _in_cone(v[t_star - 1], v[end], j + 1, dt, a_min, a_max):
            continue
        look = range(1, min(c, n - 1 - end) + 1)
        if not all(_in_cone(v[end], v[end + m], m, dt, a_min, a_max) for m in look):
            continue
        if spacing_ok is not None and not spacing_ok[end : min(n, end + c + 1)].all():
            continue
        return j
    return None


@dataclass
class WindowResult:
    """Outcome of one Eq. 3 reconstruction.

    Attributes:
        ok: Whether a feasible polynomial was found.
        speeds: The reconstructed speeds [m/s] at the indices ``t*-1 .. t*+k*`` (None if not ok).
        max_abs_accel: Largest absolute acceleration proxy [m/s^2] of the reconstructed speeds.
        reason: Why the window failed (empty if ok).
        jerk_inversions: Largest number of jerk sign inversions in a rolling window (Eq. 3j).
    """

    ok: bool
    speeds: FloatArray | None = None  # v_rec at indices t*-1 .. t*+k*
    max_abs_accel: float = np.nan
    reason: str = ""
    jerk_inversions: int = 0


def _jerk_sign_inversions(f2: FloatArray, z: int) -> int:
    """Return the largest number of sign inversions of the jerk in any rolling window of ``z`` samples (Eq. 3j)."""
    s = np.sign(f2)
    s = s[s != 0]
    if len(s) < 2:
        return 0
    flips = (s[1:] != s[:-1]).astype(int)
    if len(flips) <= z:
        return int(flips.sum())
    return int(max(flips[i : i + z].sum() for i in range(len(flips) - z + 1)))


def mp_reconstruct_window(
    x: FloatArray,
    v: FloatArray,
    a: FloatArray,
    t_star: int,
    k_star: int,
    dt: float = 0.1,
    a_rec_min: float = -5.0,
    a_rec_max: float = 3.0,
    phi: float = 1.0,
    max_jerk_inversions: int = 1,
    jerk_window: int = 10,
    leader_x: FloatArray | None = None,
    spacing_offset: FloatArray | None = None,
    h_min: float = 1.0,
) -> WindowResult:
    """Replace the speeds in one window by a constrained 5th-degree polynomial (Eq. 3).

    The speeds ``v_rec(t)`` for ``t = t*-1 .. t*+k*`` are the values of a
    5th-degree polynomial ``f(t; beta)`` (3c) that minimises
    ``max |a_rec(t)|`` with ``a_rec(t) = (f(t) - f(t-1)) / dt`` (3a, 3b),
    subject to

    * (d) ``v_rec >= 0``;
    * (e, f) ``f(t*-1) = v(t*-1)`` and ``f(t*+k*) = v(t*+k*)``;
    * (g, h) ``|f'(t*-1) - a(t*-1)| <= phi`` and
      ``|f'(t*+k*) - a(t*+k*+1)| <= phi``;
    * (i) ``a_rec_min <= f'(t) <= a_rec_max`` and
      ``a_rec_min <= a_rec(t) <= a_rec_max`` at every sample of the window
      (the formula bounds ``f'``, the text the acceleration proxy; both are
      imposed);
    * (j) at most ``max_jerk_inversions`` sign inversions of ``f''`` in any
      window of ``jerk_window`` samples (checked after the solve, since it is
      not smooth: a violation counts as infeasible);
    * (k) ``dt * sum(v_rec(t*..t*+k*)) = x(t*+k*) - x(t*-1)`` (internal
      consistency);
    * (l) optional platoon consistency (platoon post-pass):
      ``leader_x(t) - x_rec(t) - spacing_offset(t) >= h_min`` in the window.

    All constraints and the objective are linear in ``beta``; the min-max
    objective uses the epigraph form (extra variable ``z >= |a_rec|``,
    minimise ``z``) and is solved with SLSQP. Infeasible windows are rejected
    before the solve by necessary conditions at the window ends and by a
    linear-programming feasibility check.

    DEVIATION: (l) is written with centre positions, so ``spacing_offset``
    is ``(L_lead + L) / 2`` instead of the leader length in the paper (which
    uses front-bumper positions).

    Args:
        x: Positions [m] of the whole track (Eq. 1 conventions).
        v: Speeds [m/s] of the whole track.
        a: Acceleration proxies [m/s^2] of the whole track.
        t_star: Index of the first unphysical acceleration (``>= 3``).
        k_star: Window length from ``mp_find_reconstruction_window``.
        dt: Sampling interval [s].
        a_rec_min: Lower bound of 3i [m/s^2] (paper: -5).
        a_rec_max: Upper bound of 3i [m/s^2] (paper: 3).
        phi: Relaxation of the acceleration continuity [m/s^2] (paper: 1).
        max_jerk_inversions: D in 3j (paper: 1).
        jerk_window: Z of constraint 3j, the jerk window [samples] (10 = 1 s at 10 Hz).
        leader_x: Leader positions [m] aligned with ``x`` (NaN = no leader); None without a platoon constraint.
        spacing_offset: ``(L_lead + L) / 2`` [m] aligned with ``x``; needed with ``leader_x``.
        h_min: Minimum spacing [m] (paper: 1).

    Returns:
        A ``WindowResult`` with the new speeds for ``t*-1 .. t*+k*``, or ``ok = False`` with the reason.
    """
    i_start, i_end = t_star - 1, t_star + k_star
    if i_start < 2 or i_end + 1 >= len(v):
        return WindowResult(ok=False, reason="window touches the track end")
    m = i_end - i_start  # number of steps; samples 0..m
    span = dt * m
    u = np.arange(m + 1) / m  # normalised time in [0, 1]
    powers = np.arange(6)
    basis = u[:, None] ** powers[None, :]  # f at samples
    dbasis = np.zeros_like(basis)
    dbasis[:, 1:] = powers[1:] * u[:, None] ** (powers[1:] - 1)
    dbasis /= span  # df/dt
    d2basis = np.zeros_like(basis)
    d2basis[:, 2:] = powers[2:] * (powers[2:] - 1) * u[:, None] ** (powers[2:] - 2)
    d2basis /= span**2
    diff_basis = (basis[1:] - basis[:-1]) / dt  # a_rec at samples 1..m

    v0, v1 = v[i_start], v[i_end]
    a_in, a_out = a[i_start], a[i_end + 1]
    distance = x[i_end] - x[i_start]
    # Necessary conditions: (g)/(h) and (i) at the window ends require
    # [a_in - phi, a_in + phi] and [a_out - phi, a_out + phi] to meet [a_rec_min, a_rec_max]. If not, no
    # polynomial is feasible; the entry condition does not depend on k*, so the caller's enlargements all fail
    # here at no cost (same outcome and counters as solving them; tolerance as in the acceptance check).
    tol_end = 1e-6
    for a_end in (a_in, a_out):
        if a_end - phi > a_rec_max + tol_end or a_end + phi < a_rec_min - tol_end:
            return WindowResult(ok=False, reason="infeasible (end acceleration outside the bounds)")

    # Every constraint is linear in p = (beta_0..beta_5, z): G @ p + h (= 0 or >= 0).
    def row(coef_beta: npt.ArrayLike, coef_z: float = 0.0) -> FloatArray:
        """Return constraint rows over the optimisation vector ``(beta_0..beta_5, z)``.

        Args:
            coef_beta: Coefficients of ``beta``, one row (6 values) or several rows.
            coef_z: Coefficient of the epigraph variable ``z`` in every row.

        Returns:
            Array of shape (rows, 7).
        """
        coef_beta = np.atleast_2d(coef_beta)
        return np.hstack([coef_beta, np.full((len(coef_beta), 1), coef_z)])

    eq_g = np.vstack([row(basis[0]), row(basis[-1]), row(dt * basis[1:].sum(axis=0))])  # (e), (f), (k)
    eq_h = np.array([-v0, -v1, -distance])
    ineq_rows = [
        (row(-diff_basis, 1.0), np.zeros(m)),  # epigraph: z - a_rec >= 0
        (row(diff_basis, 1.0), np.zeros(m)),  # epigraph: z + a_rec >= 0
        (row(basis), np.zeros(m + 1)),  # (d) v_rec >= 0
        (row(-dbasis[0]), np.array([phi + a_in])),  # (g)
        (row(dbasis[0]), np.array([phi - a_in])),
        (row(-dbasis[-1]), np.array([phi + a_out])),  # (h)
        (row(dbasis[-1]), np.array([phi - a_out])),
        (row(-dbasis), np.full(m + 1, a_rec_max)),  # (i) on df/dt, as printed
        (row(dbasis), np.full(m + 1, -a_rec_min)),
        # (i) on the acceleration proxy a_rec, as stated in the text of the
        # paper ("the acceleration proxy in the synthetic profile is within
        # [a_Rec,min, a_Rec,max]"). DEVIATION/AMBIGUITY: the printed formula
        # bounds only df/dt at the sample instants, which lets the polynomial
        # satisfy (i) while the step accelerations are unbounded.
        (row(-diff_basis), np.full(m, a_rec_max)),
        (row(diff_basis), np.full(m, -a_rec_min)),
    ]
    if leader_x is not None:
        lead = leader_x[i_start + 1 : i_end + 1]
        offset = spacing_offset[i_start + 1 : i_end + 1]  # type: ignore[index]  # given together with leader_x
        has_leader = ~np.isnan(lead)
        if has_leader.any():
            # (l): x_rec(t) = x(t*-1) + dt * cumsum(v_rec(t*..t)), linear in beta.
            cum = dt * np.cumsum(basis[1:], axis=0)
            ineq_rows.append((row(-cum[has_leader]), (lead - x[i_start] - offset - h_min)[has_leader]))
    in_g = np.vstack([g for g, _ in ineq_rows])
    in_h = np.concatenate([h for _, h in ineq_rows])

    # Feasibility pre-check: the window problem is a linear programme (7 variables). An
    # infeasible one cannot be solved by SLSQP either, but SLSQP only gives up after maxiter iterations, and
    # that for every enlarged window: the cause of the run times of hours on noisy tracks. HiGHS decides
    # feasibility in about a millisecond; the constraints are relaxed by the acceptance tolerance of the
    # SLSQP solution (1e-6), so a window SLSQP could accept is never skipped and the results are unchanged.
    tol = 1e-6
    lp = linprog(
        np.zeros(7),
        A_ub=np.vstack([-in_g, eq_g, -eq_g]),
        b_ub=np.concatenate([in_h + tol, -eq_h + tol, eq_h + tol]),
        bounds=[(None, None)] * 7,
        method="highs",
    )
    if lp.status == 2:
        return WindowResult(ok=False, reason="infeasible (LP pre-check)")

    # Start from the linear speed profile between the end speeds.
    lin = np.linalg.lstsq(basis, v0 + (v1 - v0) * u, rcond=None)[0]
    p0 = np.concatenate([lin, [np.max(np.abs(diff_basis @ lin)) + 1.0]])
    objective_grad = np.zeros(7)
    objective_grad[6] = 1.0
    res = minimize(
        lambda p: p[6],
        p0,
        jac=lambda p: objective_grad,
        method="SLSQP",
        constraints=[
            {"type": "eq", "fun": lambda p: eq_g @ p + eq_h, "jac": lambda p: eq_g},
            {"type": "ineq", "fun": lambda p: in_g @ p + in_h, "jac": lambda p: in_g},
        ],
        options={"maxiter": 300, "ftol": 1e-9},
    )
    params = res.x[:6]
    violation = max(
        float(np.max(np.abs(eq_g @ res.x + eq_h))),
        float(np.max(-np.minimum(in_g @ res.x + in_h, 0.0), initial=0.0)),
    )
    if not res.success or violation > 1e-6:
        return WindowResult(ok=False, reason=f"infeasible ({res.message.strip()}, violation {violation:.2g})")
    inversions = _jerk_sign_inversions(d2basis @ params, jerk_window)
    if inversions > max_jerk_inversions:
        return WindowResult(ok=False, reason=f"jerk sign inversions {inversions} > {max_jerk_inversions}")
    speeds = basis @ params
    speeds[0], speeds[-1] = v0, v1  # exact end values (equality constraints hold to 1e-6)
    return WindowResult(
        ok=True, speeds=speeds, max_abs_accel=float(np.max(np.abs(np.diff(speeds) / dt))), jerk_inversions=inversions
    )


def reconstruct_constrained_windows(
    x: npt.ArrayLike,
    config: MontaninoPunzoConfig,
    *,
    dt: float | None = None,
    leader_x: FloatArray | None = None,
    spacing_offset: FloatArray | None = None,
    vehicle_id: Hashable | None = None,
    counters: dict[str, int] | None = None,
) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Run Step 3 (Sec. 2.3.2) on its own: scan the track and reconstruct every unphysical window.

    Starting at the first sample whose acceleration proxy leaves
    ``[window_a_min_mps2, window_a_max_mps2]``, the window end is searched with Eq. 2
    and the speeds are replaced with Eq. 3; an infeasible window is enlarged
    to the next compatible end (up to ``max_window_sec``, otherwise it is left
    as it is). Scanning continues after the window.

    With ``leader_x``/``spacing_offset`` the platoon constraints Eq. 2e and
    Eq. 3l are added (platoon post-pass). As in the paper, only windows
    triggered by an unphysical acceleration are reconstructed; a negative
    spacing elsewhere is not a trigger.

    Args:
        x: Positions [m] at spacing ``dt``.
        config: Reconstruction parameters; Step 3 uses the Eq. 2 and Eq. 3 bounds (``window_*``, ``rec_*``,
            ``phi_mps2``, ``max_jerk_inversions``, ``jerk_window_sec``), ``max_window_sec`` and ``h_min_m``.
        dt: Sampling interval [s]; None uses ``1 / config.rate_hz``.
        leader_x: Leader positions [m] aligned with ``x`` (NaN = no leader); None without platoon constraint.
        spacing_offset: ``(L_lead + L) / 2`` [m] aligned with ``x``; needed with ``leader_x``.
        vehicle_id: Only used in log messages.
        counters: Dict whose ``windows``, ``windows_enlarged`` and ``windows_failed`` entries are incremented
            (created if missing); None uses a private dict.

    Returns:
        ``(x_new, window_changed)``: the positions [m] and the mask of the samples inside reconstructed windows.
    """
    if dt is None:
        dt = 1.0 / config.rate_hz
    window_a_min, window_a_max, window_lookahead = (
        config.window_a_min_mps2, config.window_a_max_mps2, config.window_lookahead
    )  # fmt: skip
    rec_a_min, rec_a_max, phi = config.rec_a_min_mps2, config.rec_a_max_mps2, config.phi_mps2
    max_jerk_inversions, h_min = config.max_jerk_inversions, config.h_min_m
    if counters is None:
        counters = {}
    for key in ("windows", "windows_enlarged", "windows_failed"):
        counters.setdefault(key, 0)
    x2 = np.asarray(x, dtype=float).copy()
    window_changed = np.zeros(len(x2), dtype=bool)
    spacing_ok = None
    if leader_x is not None:
        spacing_ok = np.isnan(leader_x) | (leader_x - x2 - spacing_offset >= h_min)
    jerk_window = max(2, int(round(config.jerk_window_sec / dt)))
    max_window = int(round(config.max_window_sec / dt))
    v, a = mp_speed_acceleration(x2, dt)
    t = 3
    while t < len(x2) - 1:
        if window_a_min <= a[t] <= window_a_max or np.isnan(a[t]):
            t += 1
            continue
        start_j, result, k_star = 1, None, None
        while True:
            k_star = mp_find_reconstruction_window(
                v, t, dt, window_a_min, window_a_max, window_lookahead, start_j, spacing_ok, max_j=max_window
            )
            if k_star is None or k_star > max_window:
                break
            result = mp_reconstruct_window(
                x2, v, a, t, k_star, dt, rec_a_min, rec_a_max, phi, max_jerk_inversions, jerk_window,
                leader_x, spacing_offset, h_min,
            )  # fmt: skip
            if result.ok:
                break
            logger.debug(f"MP vehicle {vehicle_id}: window t*={t}, k*={k_star} infeasible ({result.reason}); enlarging")
            counters["windows_enlarged"] += 1
            start_j = k_star + 1
        if result is None or not result.ok:
            counters["windows_failed"] += 1
            logger.debug(f"MP vehicle {vehicle_id}: no feasible window from t*={t}; left as is")
            t += 1
            continue
        i_start, i_end = t - 1, t + k_star  # type: ignore[operator]  # k_star is set when result.ok
        v[i_start : i_end + 1] = result.speeds
        x2 = _positions_from_speed(x2[0], v, dt)
        window_changed[i_start : i_end + 1] = True
        counters["windows"] += 1
        v, a = mp_speed_acceleration(x2, dt)
        t = i_end + 1
    return x2, window_changed


@dataclass
class VehicleReconstruction:
    """Result of ``reconstruct_vehicle`` at the reconstruction rate.

    Attributes:
        x: Reconstructed positions [m].
        v: Eq. 1 speeds [m/s] (``v[0]`` NaN).
        a: Eq. 1 acceleration proxies [m/s^2] (``a[0]``, ``a[1]`` NaN).
        outlier_changed: Positions replaced by Step 1.
        window_changed: Samples inside windows reconstructed by Step 3.
        counters: ``outlier_positions``, ``windows``, ``windows_enlarged``, ``windows_failed``.
    """

    x: FloatArray
    v: FloatArray
    a: FloatArray
    outlier_changed: npt.NDArray[np.bool_]
    window_changed: npt.NDArray[np.bool_]
    counters: dict[str, int] = field(default_factory=dict)


def reconstruct_vehicle(
    x: npt.ArrayLike,
    config: MontaninoPunzoConfig,
    *,
    dt: float | None = None,
    leader_x: FloatArray | None = None,
    spacing_offset: FloatArray | None = None,
    vehicle_id: Hashable | None = None,
) -> VehicleReconstruction:
    """Run Steps 1-4 of the reconstruction for one vehicle.

    DEVIATION: ``config.max_window_sec`` limits the reconstruction window; the paper sets no limit.

    Args:
        x: Longitudinal positions [m] at constant spacing ``dt``.
        config: Reconstruction parameters (Step 1 ``outlier_*``, Steps 2/4 ``lowpass_*``, ``filter_*`` and
            ``edge_method``, Step 3 as in ``reconstruct_constrained_windows``); ``platoon_consistency`` and the
            track-end trimming are not used here.
        dt: Sampling interval [s] (0.1 s in the paper); None uses ``1 / config.rate_hz``.
        leader_x: Leader positions [m] aligned with ``x`` for the optional platoon constraint; None for none.
        spacing_offset: ``(L_lead + L) / 2`` [m] aligned with ``x``.
        vehicle_id: Only used in log messages.

    Returns:
        A ``VehicleReconstruction`` with positions, Eq. 1 speeds and accelerations, masks of the positions changed
        by Step 1 and by Step 3, and counters (``outlier_positions``, ``windows``, ``windows_enlarged``,
        ``windows_failed``).
    """
    if dt is None:
        dt = 1.0 / config.rate_hz
    x = np.asarray(x, dtype=float)
    fs = 1.0 / dt
    counters = {"outlier_positions": 0, "windows": 0, "windows_enlarged": 0, "windows_failed": 0}
    lowpass = (
        config.lowpass_cutoff_hz, config.lowpass_order, config.filter_zero_phase, config.filter_padlen_sec,
        config.edge_method,
    )  # fmt: skip

    # Step 1
    x1, outlier_changed = mp_remove_outliers(
        x, dt, config.outlier_accel_max_mps2, config.outlier_decel_min_mps2, config.outlier_reference_points
    )
    counters["outlier_positions"] = int(outlier_changed.sum())

    # Step 2
    v, _ = mp_speed_acceleration(x1, dt)
    v[1:] = mp_lowpass_speed(v[1:], fs, *lowpass)  # type: ignore[arg-type]  # edge_method is checked by the config
    x2 = _positions_from_speed(x1[0], v, dt)

    # Step 3
    x2, window_changed = reconstruct_constrained_windows(
        x2, config, dt=dt, leader_x=leader_x, spacing_offset=spacing_offset, vehicle_id=vehicle_id, counters=counters
    )

    # Step 4
    v, _ = mp_speed_acceleration(x2, dt)
    v[1:] = mp_lowpass_speed(v[1:], fs, *lowpass)  # type: ignore[arg-type]  # edge_method is checked by the config
    x4 = _positions_from_speed(x2[0], v, dt)
    v, a = mp_speed_acceleration(x4, dt)
    return VehicleReconstruction(
        x=x4, v=v, a=a, outlier_changed=outlier_changed, window_changed=window_changed, counters=counters
    )


#: Keyword names of the former flat signatures -> ``MontaninoPunzoConfig`` fields.
_FLAT_NAMES = {
    "outlier_accel_max": "outlier_accel_max_mps2",
    "outlier_decel_min": "outlier_decel_min_mps2",
    "outlier_reference_points": "outlier_reference_points",
    "lowpass_cutoff_hz": "lowpass_cutoff_hz",
    "lowpass_order": "lowpass_order",
    "filter_zero_phase": "filter_zero_phase",
    "filter_padlen_s": "filter_padlen_sec",
    "filter_edge_method": "edge_method",
    "window_a_min": "window_a_min_mps2",
    "window_a_max": "window_a_max_mps2",
    "window_lookahead": "window_lookahead",
    "rec_a_min": "rec_a_min_mps2",
    "rec_a_max": "rec_a_max_mps2",
    "phi": "phi_mps2",
    "max_jerk_inversions": "max_jerk_inversions",
    "jerk_window_s": "jerk_window_sec",
    "max_window_s": "max_window_sec",
    "h_min": "h_min_m",
}


def _flat_config(**flat: Any) -> MontaninoPunzoConfig:  # Any: the values as passed
    """Return a ``MontaninoPunzoConfig`` with the former flat keyword arguments set unchanged.

    The values are assigned after construction, so ``edge_method`` is not checked: the flat functions never
    checked it (an unknown value filtered like ``"pad"``).
    """
    config = MontaninoPunzoConfig()
    for name, value in flat.items():
        setattr(config, _FLAT_NAMES[name], value)
    return config


def _mp_constrained_reconstruction_flat(
    x: npt.ArrayLike, dt: float = 0.1, window_a_min: float = -3.0, window_a_max: float = 2.0,
    window_lookahead: int = 5, rec_a_min: float = -5.0, rec_a_max: float = 3.0, phi: float = 1.0,
    max_jerk_inversions: int = 1, jerk_window_s: float = 1.0, max_window_s: float = 10.0,
    leader_x: FloatArray | None = None, spacing_offset: FloatArray | None = None, h_min: float = 1.0,
    vehicle_id: Hashable | None = None, counters: dict[str, int] | None = None,
) -> tuple[FloatArray, npt.NDArray[np.bool_]]:  # fmt: skip
    """Run ``reconstruct_constrained_windows`` with the flat signature of ``mp_constrained_reconstruction``."""
    config = _flat_config(
        window_a_min=window_a_min, window_a_max=window_a_max, window_lookahead=window_lookahead,
        rec_a_min=rec_a_min, rec_a_max=rec_a_max, phi=phi, max_jerk_inversions=max_jerk_inversions,
        jerk_window_s=jerk_window_s, max_window_s=max_window_s, h_min=h_min,
    )  # fmt: skip
    return reconstruct_constrained_windows(
        x, config, dt=dt, leader_x=leader_x, spacing_offset=spacing_offset, vehicle_id=vehicle_id, counters=counters
    )


def _mp_reconstruct_vehicle_flat(
    x: npt.ArrayLike, dt: float = 0.1, outlier_accel_max: float = 5.0, outlier_decel_min: float = -8.0,
    outlier_reference_points: int = 10, lowpass_cutoff_hz: float = 0.5, lowpass_order: int = 1,
    filter_zero_phase: bool = True, filter_padlen_s: float | None = None,
    filter_edge_method: Literal["pad", "gust"] = "pad", window_a_min: float = -3.0, window_a_max: float = 2.0,
    window_lookahead: int = 5, rec_a_min: float = -5.0, rec_a_max: float = 3.0, phi: float = 1.0,
    max_jerk_inversions: int = 1, jerk_window_s: float = 1.0, max_window_s: float = 10.0,
    leader_x: FloatArray | None = None, spacing_offset: FloatArray | None = None, h_min: float = 1.0,
    vehicle_id: Hashable | None = None,
) -> VehicleReconstruction:  # fmt: skip
    """Run ``reconstruct_vehicle`` with the flat signature of the former ``mp_reconstruct_vehicle``."""
    config = _flat_config(
        outlier_accel_max=outlier_accel_max, outlier_decel_min=outlier_decel_min,
        outlier_reference_points=outlier_reference_points, lowpass_cutoff_hz=lowpass_cutoff_hz,
        lowpass_order=lowpass_order, filter_zero_phase=filter_zero_phase, filter_padlen_s=filter_padlen_s,
        filter_edge_method=filter_edge_method, window_a_min=window_a_min, window_a_max=window_a_max,
        window_lookahead=window_lookahead, rec_a_min=rec_a_min, rec_a_max=rec_a_max, phi=phi,
        max_jerk_inversions=max_jerk_inversions, jerk_window_s=jerk_window_s, max_window_s=max_window_s,
        h_min=h_min,
    )  # fmt: skip
    return reconstruct_vehicle(
        x, config, dt=dt, leader_x=leader_x, spacing_offset=spacing_offset, vehicle_id=vehicle_id
    )


# flat signatures for code that predates MontaninoPunzoConfig (rga, sgr-kin); not public
mp_constrained_reconstruction = _mp_constrained_reconstruction_flat
mp_reconstruct_vehicle = _mp_reconstruct_vehicle_flat


# =============================================================================
# Bridge between native timestamps and the 10 Hz reconstruction grid
# =============================================================================
@dataclass
class TrackKinematics:
    """MP result of one vehicle, on its native time stamps and on the reconstruction grid.

    Attributes:
        pos_lon: Position [m] at the native time stamps; used by Steps 4-5.
        speed_mps: Speed [m/s] at the native time stamps.
        acceleration: Acceleration [m/s^2] at the native time stamps.
        reconstructed: Per native sample: its nearest grid point was changed by Step 1 or Step 3.
        counters: Step counters of ``reconstruct_vehicle``.
        grid_ns: Reconstruction grid (int64 ns since the epoch, whole multiples of ``1 / rate_hz``, like the output
            grid).
        grid_pos_lon: Reconstructed position [m] on ``grid_ns``.
        grid_speed_mps: Speed [m/s] on ``grid_ns`` (Eq. 1 differences centred on the grid points).
        grid_acceleration: Acceleration [m/s^2] on ``grid_ns`` (centred like the speed).
        grid_reconstructed: Per grid point: changed by Step 1 or Step 3. The pipeline writes the grid values into
            the output when the output grid has the same rate.
    """

    pos_lon: FloatArray
    speed_mps: FloatArray
    acceleration: FloatArray
    reconstructed: npt.NDArray[np.bool_]
    counters: dict[str, int] = field(default_factory=dict)
    grid_ns: npt.NDArray[np.int64] | None = None
    grid_pos_lon: FloatArray | None = None
    grid_speed_mps: FloatArray | None = None
    grid_acceleration: FloatArray | None = None
    grid_reconstructed: npt.NDArray[np.bool_] | None = None


def _interp_to_grid(
    times_ns: npt.NDArray[np.int64], x: npt.ArrayLike, step: int
) -> tuple[npt.NDArray[np.int64], FloatArray]:
    """Interpolate the positions linearly onto the grid points within the native time span.

    Used when a grid bin holds at most one native sample (native rate at or below the grid rate). The
    end-bin tests of ``mp_bin_to_grid`` do not apply there: with a drifting native clock (e.g. 9.99 Hz)
    every sample is up to half a step off its grid point, the offset test dropped bin after bin from
    both ends (up to 60 s per track), and those parts were extrapolated with the end speed. Grid
    points up to 10 % of the step outside the native span take the end position. Empty arrays if the
    grid has fewer than 3 points.
    """
    t0 = int(times_ns[0])
    rel = (times_ns - t0).astype(float)
    tol = 0.1 * step
    k0 = int(np.ceil((t0 - tol) / step))
    k1 = int(np.floor((int(times_ns[-1]) + tol) / step))
    if k1 - k0 < 2:
        return np.array([], dtype=np.int64), np.array([])
    grid_ns = np.arange(k0, k1 + 1, dtype=np.int64) * step
    return grid_ns, np.interp((grid_ns - t0).astype(float), rel, np.asarray(x, dtype=float))


def mp_bin_to_grid(
    times_ns: npt.NDArray[np.int64], x: FloatArray, rate_hz: float = 10.0
) -> tuple[npt.NDArray[np.int64], FloatArray]:
    """Average the native samples within bins centred on the common grid ``k / rate_hz``.

    DEVIATION from running the method at the native rate (see the module
    docstring of the pipeline integration): the paper's thresholds refer to
    ``dt = 0.1 s``; at 30 Hz the position noise would turn into acceleration
    noise about nine times larger. The bin average also acts as an
    anti-aliasing filter. The grid is anchored at whole multiples of the
    step (counted from the Unix epoch), like the output grid. Bins at the
    track ends that hold fewer samples than a full bin, or whose samples lie
    one-sided (mean sample time more than 10 % of the step away from the
    grid point, e.g. 0 and 40 ms at 25 Hz), are left out (their average
    would be biased in time); empty bins inside the track are filled by
    linear interpolation. If the bins hold at most one sample (native rate
    at or below the grid rate), the positions are interpolated instead
    (``_interp_to_grid``).

    Args:
        times_ns: Native time stamps as int64 nanoseconds, increasing.
        x: Native positions [m].
        rate_hz: Reconstruction rate [Hz].

    Returns:
        ``(grid_ns, x_grid)``: grid times (int64 ns) and bin-averaged positions [m]; empty arrays if the track is
        too short.
    """
    step = int(round(C.NS_PER_S / rate_hz))
    half = step // 2
    k = np.floor((times_ns + half) / step).astype(np.int64)  # bin index: nearest grid point
    k_all = np.arange(k.min(), k.max() + 1)
    sums = np.bincount(k - k.min(), weights=x, minlength=len(k_all))
    counts = np.bincount(k - k.min(), minlength=len(k_all))
    full = np.median(counts[counts > 0]) if (counts > 0).any() else 0
    if full <= 1:
        return _interp_to_grid(times_ns, x, step)
    # Drop partial bins at the two ends.
    first = 0
    while first < len(k_all) and counts[first] < full:
        first += 1
    last = len(k_all) - 1
    while last >= first and counts[last] < full:
        last -= 1
    if last - first < 2:
        return np.array([], dtype=np.int64), np.array([])
    # At 25 Hz a bin holds 2 or 3 samples, so the median count is 2 and a one-sided end bin (e.g.
    # samples at 0 and 40 ms, mean time 20 ms) passes the count test; its average would be placed
    # 20 ms off and produce a spurious acceleration. End bins whose mean sample time is more than
    # 10 % of the step away from their grid point are therefore dropped as well.
    t_off = np.bincount(k - k.min(), weights=(times_ns - k * step).astype(float), minlength=len(k_all))
    with np.errstate(invalid="ignore", divide="ignore"):
        off = np.abs(t_off / np.maximum(counts, 1))
    while first <= last and (counts[first] == 0 or off[first] > 0.1 * step):
        first += 1
    while last >= first and (counts[last] == 0 or off[last] > 0.1 * step):
        last -= 1
    if last - first < 2:
        return np.array([], dtype=np.int64), np.array([])
    k_keep = k_all[first : last + 1]
    c = counts[first : last + 1]
    s = sums[first : last + 1]
    x_grid = np.full(len(k_keep), np.nan)
    x_grid[c > 0] = s[c > 0] / c[c > 0]
    if (c == 0).any():
        good = c > 0
        x_grid[~good] = np.interp(k_keep[~good], k_keep[good], x_grid[good])
    return k_keep * step, x_grid


def reconstruct_track(
    times_ns: npt.NDArray[np.int64],
    x: FloatArray,
    config: MontaninoPunzoConfig,
    *,
    vehicle_id: Hashable | None = None,
) -> TrackKinematics | None:
    """Run the reconstruction for one native track and map the result back.

    The native positions are averaged onto the grid of ``config.rate_hz``
    (``mp_bin_to_grid``) and reconstructed with ``reconstruct_vehicle``. On
    the grid, speeds and accelerations are centred on the grid points: the
    Eq. 1 speed difference belongs to the interval midpoint ``t - dt/2`` and
    the acceleration difference to ``t - dt``, so both are interpolated
    linearly onto the grid points.

    For the native timestamps (needed by Steps 4-5) positions, speeds and
    accelerations are interpolated from the grid values with a monotone
    cubic (PCHIP) interpolant, not linearly: linear interpolation of
    positions gives piecewise-constant derivatives and thus artificial jerk
    sign changes. Positions outside the grid are extrapolated with the end
    speeds; speeds and accelerations there take the end values.

    Args:
        times_ns: Native time stamps as int64 nanoseconds, increasing.
        x: Native longitudinal positions [m].
        config: Reconstruction parameters; ``rate_hz`` is the reconstruction rate [Hz].
        vehicle_id: Only used in log messages.

    Returns:
        A ``TrackKinematics`` at the native time stamps, or None if the track is shorter than 2 s at the
        reconstruction rate.
    """
    return _track_kinematics(
        times_ns,
        x,
        config.rate_hz,
        lambda x_grid, dt: reconstruct_vehicle(x_grid, config, dt=dt, vehicle_id=vehicle_id),
    )


def _track_kinematics(
    times_ns: npt.NDArray[np.int64],
    x: FloatArray,
    rate_hz: float,
    reconstruct: Callable[[FloatArray, float], VehicleReconstruction],
) -> TrackKinematics | None:
    """Bin onto the grid, run ``reconstruct(x_grid, dt)`` and map the result back (see ``reconstruct_track``)."""
    grid_ns, x_grid = mp_bin_to_grid(times_ns, x, rate_hz)
    if len(grid_ns) < int(2 * rate_hz):
        return None
    dt = 1.0 / rate_hz
    rec = reconstruct(x_grid, dt)
    t_grid = (grid_ns - grid_ns[0]) / C.NS_PER_S
    t_nat = (times_ns - grid_ns[0]) / C.NS_PER_S

    grid_speed = np.interp(t_grid, t_grid[1:] - dt / 2, rec.v[1:])
    grid_acc = np.interp(t_grid, t_grid[2:] - dt, rec.a[2:])

    t_in = np.clip(t_nat, 0.0, t_grid[-1])
    pos = PchipInterpolator(t_grid, rec.x)(t_in)
    before, beyond = t_nat < 0, t_nat > t_grid[-1]
    pos[before] = rec.x[0] + grid_speed[0] * t_nat[before]
    pos[beyond] = rec.x[-1] + grid_speed[-1] * (t_nat[beyond] - t_grid[-1])
    speed = PchipInterpolator(t_grid, grid_speed)(t_in)
    acc = PchipInterpolator(t_grid, grid_acc)(t_in)

    changed = rec.outlier_changed | rec.window_changed
    nearest = np.clip(np.round(t_nat / dt).astype(int), 0, len(t_grid) - 1)
    return TrackKinematics(
        pos_lon=pos,
        speed_mps=speed,
        acceleration=acc,
        reconstructed=changed[nearest],
        counters=rec.counters,
        grid_ns=grid_ns,
        grid_pos_lon=rec.x,
        grid_speed_mps=grid_speed,
        grid_acceleration=grid_acc,
        grid_reconstructed=changed,
    )


def _mp_track_kinematics_flat(
    times_ns: npt.NDArray[np.int64],
    x: FloatArray,
    rate_hz: float = 10.0,
    **params: Any,  # Any: keyword arguments of the former mp_reconstruct_vehicle
) -> TrackKinematics | None:
    """Run ``reconstruct_track`` with the flat signature of the former ``mp_track_kinematics``."""
    return _track_kinematics(times_ns, x, rate_hz, lambda x_grid, dt: mp_reconstruct_vehicle(x_grid, dt, **params))


# flat signature for code that predates MontaninoPunzoConfig (rga, sgr-kin); not public
mp_track_kinematics = _mp_track_kinematics_flat
