# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Assign lanes with a hidden Markov model (``lanes.assignment_method = "hmm"``).

Plain-language overview:

The lane a vehicle is in cannot be observed directly; only its lateral
position ``d`` (``pos_lat``) is measured, with noise and with the vehicle
wandering inside its lane. A **hidden Markov model (HMM)** describes this
with two ingredients:

* **Emission**: how likely a measured ``d`` is if the vehicle is in lane
  ``k``. Here: a bell curve (Gaussian) around the lane centre ``c_k(s)`` at
  the vehicle's longitudinal position ``s``, with the lane's lateral spread
  ``sigma_k``; a small floor ``epsilon`` keeps single outliers from forcing
  a lane change (see ``emission_logprob`` for the two floor variants).
* **Transition**: how likely the vehicle switches to a neighbouring lane
  between two samples. Switching is rare in general (``rate_background``
  per second) but likely inside an interval in which the lane-change
  detector of Step 5 saw a lateral manoeuvre, towards the detected side
  (``rate_in_event`` per second). Rates are per second and converted to a
  probability per sample with ``p = 1 - exp(-rate * dt)``, so the model
  behaves the same at 10, 25 or 30 Hz. Jumps over more than one lane per
  sample are impossible.

From these, two standard algorithms compute

* the single most probable lane sequence of the whole track (**Viterbi**):
  it trades off "stay close to a lane centre" against "do not switch
  without reason" over the whole trajectory at once, instead of deciding
  each sample on its own;
* for every sample the probability of each lane given *all* measurements
  of the track (**forward-backward**; this probability is the
  **posterior**). The posterior of the chosen lane is reported as
  ``lane_confidence`` and its lead over the second-best lane as
  ``lane_posterior_margin``.

All computations run in log space (sums of logarithms instead of products
of small probabilities; ``log-sum-exp`` for sums of probabilities), which is
numerically stable. Many vehicles are processed together as one padded
array, so the cost is O(T * K) per vehicle with K <= 6 lanes, vectorised
over vehicles.

Events:

Every change of the decoded lane is a lane change at the first sample in the
new lane. If it lies inside a detector interval, the interval gives start
and end (``detected_by = "detector+hmm"``); otherwise start and end are
found by following the smoothed lateral velocity backwards and forwards
until it drops below the detector threshold (``detected_by = "hmm"``, e.g.
slow drifts the detector misses). A detector interval without a lane change
is a ``lateral_excursion``. A change A -> B -> A inside one detector
interval is collapsed to A and the interval counts as an excursion (as in
the heuristic correction). Consecutive detector intervals less than
``merge_gap_s`` (1 s) apart count as one interval here: the detector often
splits an excursion into the move out and the move back.

Space-time feasibility (``resolve_conflicts_hmm``) and the alternating
estimation of lanes and lane geometry (``em_lane_assignment``) build on the
per-vehicle decoding.

Conventions: ``pos_lon`` (``s``) [m] runs along the travel direction,
``pos_lat`` (``d``) [m] is positive to the left; lane 0 is the auxiliary or
ramp lane, 1 the rightmost main lane (increasing to the left), -1 not
assigned.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import medfilt

from trajlab import conventions as C
from trajlab.typing import EventFrame, FloatArray, TrackFrame

if TYPE_CHECKING:
    from trajlab.road_layout import AuxLaneZone
from trajlab.processing.lanes.correction import (
    EVENT_LANE_CHANGE,
    EVENT_LATERAL_EXCURSION,
    _odd_samples,
    sewma_alpha,
    sewma_filter,
)

logger = logging.getLogger(__name__)

#: Finite stand-in for log(0) (impossible states), so that sums stay finite.
NEG_INF = -1e30
#: Factor from the median absolute deviation to the standard deviation of a normal distribution.
MAD_TO_SIGMA = 1.4826
#: Numerical guard [s] for inclusive time comparisons.
EPS = 1e-9
#: Floor of probabilities before their logarithm and of normalising sums.
PROB_FLOOR = 1e-300


# =============================================================================
# Geometry: lane centres c_k(s) and spreads sigma_k
# =============================================================================
@dataclass
class LaneGeometry:
    """Lane centres along the road and lateral spreads.

    Attributes:
        s: Increasing longitudinal positions [m] at which the centres are given.
        centers: Lane ID -> centre [m] at ``s`` (NaN where the lane is not known; interpolated between the known
            values by ``center_at``).
        sigma: Lane ID -> lateral spread [m].
        zones: ``AuxLaneZone`` list; lane 0 is a valid state only inside.
        lat_range: ``(min, max)`` of the observed lateral positions [m], for the uniform outlier floor.
        zone_margin_m: Lane 0 stays valid this far [m] beyond both ends of a zone, so that a vehicle observed from
            (until) the very end of a zone is not forced into lane 1 by a few samples just outside it.
        extrapolate: True (default) holds the centres constant beyond a lane's known range. False (set when
            lane-count zones are configured): a lane exists only within its known range +- ``extrapolate_margin_m``
            and is an impossible state elsewhere (lane gain or drop).
        extrapolate_margin_m: Margin [m] of the known range when ``extrapolate`` is False.
    """

    s: FloatArray
    centers: dict[int, FloatArray]
    sigma: dict[int, float]
    zones: list[AuxLaneZone] = field(default_factory=list)
    lat_range: tuple[float, float] = (-5.0, 15.0)
    zone_margin_m: float = 10.0
    extrapolate: bool = True
    extrapolate_margin_m: float = 25.0

    @property
    def lanes(self) -> list[int]:
        """Lane IDs in increasing order."""
        return sorted(self.centers)

    def center_at(self, lane: int, s: FloatArray) -> FloatArray:
        """Return the centre of one lane at the given longitudinal positions.

        Linear between the known values, constant beyond the known range (with ``extrapolate``; NaN beyond the range
        plus margin without it); all NaN if the lane has no known value.

        Args:
            lane: Lane ID (a key of ``centers``).
            s: Longitudinal positions [m].

        Returns:
            Lateral centre of the lane per position [m].
        """
        c = self.centers[lane]
        ok = ~np.isnan(c)
        if not ok.any():
            return np.full(np.shape(s), np.nan)
        out = np.interp(s, self.s[ok], c[ok])
        if not self.extrapolate:
            lo, hi = self.s[ok].min() - self.extrapolate_margin_m, self.s[ok].max() + self.extrapolate_margin_m
            out = np.where((np.asarray(s) >= lo) & (np.asarray(s) <= hi), out, np.nan)
        return out

    def in_zone(self, s: FloatArray) -> npt.NDArray[np.bool_]:
        """Return whether each position lies in an auxiliary-lane zone, i.e. where lane 0 is a valid state.

        Args:
            s: Longitudinal positions [m].

        Returns:
            Boolean mask, True inside a zone extended by ``zone_margin_m`` at both ends.
        """
        mask = np.zeros(np.shape(s), dtype=bool)
        for zone in self.zones:
            mask |= (s >= zone.lon_start - self.zone_margin_m) & (s <= zone.lon_end + self.zone_margin_m)
        return mask


def _smooth_profile(values: FloatArray, sigma_bins: float) -> FloatArray:
    """Smooth a profile with a Gaussian of ``sigma_bins`` bins, ignoring NaNs (normalised convolution).

    Bins that were NaN stay NaN where less than 20 % of the kernel weight falls on known values.
    """
    from scipy.ndimage import gaussian_filter1d

    ok = ~np.isnan(values)
    if sigma_bins <= 0 or not ok.any():
        return values
    num = gaussian_filter1d(np.where(ok, values, 0.0), sigma_bins, mode="nearest")
    den = gaussian_filter1d(ok.astype(float), sigma_bins, mode="nearest")
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-12), np.nan)
    out[~ok & (den < 0.2)] = np.nan
    return out


def estimate_sigma(df: TrackFrame, geometry: LaneGeometry, label_col: str, exclude: npt.NDArray[np.bool_],
                   floor_m: float) -> dict[int, float]:  # fmt: skip
    """Estimate the robust lateral spread per lane: 1.4826 * MAD of ``d - c_k(s)`` of the labelled points.

    Args:
        df: Samples with ``pos_lon``, ``pos_lat`` and ``label_col``.
        geometry: Lane geometry (``centers`` are used).
        label_col: Column of the lane labels.
        exclude: Per row of ``df``: leave the sample out (e.g. inside detector intervals).
        floor_m: Minimum spread [m].

    Returns:
        Lane ID -> spread [m], at least ``floor_m``; ``max(floor_m, 0.5)`` for lanes with fewer than 20 samples.
    """
    sigma = {}
    s = df[C.POS_LON].to_numpy(dtype=float)
    d = df[C.POS_LAT].to_numpy(dtype=float)
    labels = df[label_col].to_numpy()
    for lane in geometry.lanes:
        m = (labels == lane) & ~exclude
        if m.sum() < 20:
            sigma[lane] = max(floor_m, 0.5)
            continue
        r = d[m] - geometry.center_at(lane, s[m])
        r = r[~np.isnan(r)]
        mad = np.median(np.abs(r - np.median(r))) if len(r) else 0.0
        sigma[lane] = max(floor_m, MAD_TO_SIGMA * float(mad))
    return sigma


def geometry_from_tracker(
    lane_centers: pd.DataFrame,
    df: TrackFrame,
    zones: Iterable[AuxLaneZone] | None,
    exclude: npt.NDArray[np.bool_],
    sigma_floor_m: float = 0.4,
    label_col: str = C.LANE,
) -> LaneGeometry:
    """Build the lane geometry from the Step 4 GMM tracker centres.

    Lane 0 (auxiliary) has no tracker centre: with zones it is the median of the points labelled 0 per 50 m bin,
    or, where there are none, ``c_1 - lane width``. ``sigma_k`` comes from ``estimate_sigma`` on the Step 4 labels
    outside ``exclude`` (detector intervals).

    Args:
        lane_centers: Tracker centres with ``km_bin`` [m], ``lane`` and ``center_y`` [m]
            (``estimate_lanes_rolling_tracker``); only main lanes are used.
        df: Samples of the direction with ``pos_lon``, ``pos_lat`` and ``label_col``.
        zones: ``AuxLaneZone`` intervals; None or empty for none.
        exclude: Per row of ``df``: leave the sample out of the spread estimate.
        sigma_floor_m: Minimum lateral spread [m].
        label_col: Column of the Step 4 lane labels.

    Returns:
        The lane geometry.
    """
    pivot = lane_centers.pivot_table(index="km_bin", columns=C.LANE, values="center_y", aggfunc="mean").sort_index()
    pivot = pivot[[c for c in pivot.columns if c >= C.FIRST_MAIN_LANE]]  # type: ignore[operator]  # pandas-stubs: columns
    s = pivot.index.to_numpy(dtype=float)
    centers = {int(k): pivot[k].to_numpy(dtype=float) for k in pivot.columns}
    lat = df[C.POS_LAT].to_numpy(dtype=float)
    geometry = LaneGeometry(s=s, centers=centers, sigma={}, zones=list(zones or []),
                            lat_range=(float(np.nanmin(lat)), float(np.nanmax(lat))))  # fmt: skip
    if zones and C.FIRST_MAIN_LANE in centers:
        geometry.centers[C.AUX_LANE] = _aux_center(geometry, df, label_col)
    geometry.sigma = estimate_sigma(df, geometry, label_col, exclude, sigma_floor_m)
    return geometry


def _aux_center(geometry: LaneGeometry, df: TrackFrame, label_col: str, bin_m: float = 50.0) -> FloatArray:
    """Return the auxiliary-lane centre [m] at ``geometry.s`` from the samples labelled 0.

    The median ``pos_lat`` per ``bin_m`` bin with at least 10 samples, interpolated, within one bin of the observed
    range; elsewhere (or with fewer than 20 samples in total) one lane width right of lane 1 (lane width: median
    distance of lanes 1 and 2, else 3.75 m).
    """
    c1 = geometry.center_at(C.FIRST_MAIN_LANE, geometry.s)
    width: float
    if C.FIRST_MAIN_LANE + 1 in geometry.centers:
        width = np.nanmedian(geometry.center_at(C.FIRST_MAIN_LANE + 1, geometry.s) - c1)
    else:
        width = 3.75
    fallback = c1 - width
    aux = df[df[label_col] == C.AUX_LANE]
    if len(aux) < 20:
        return fallback
    b = np.round(aux[C.POS_LON].to_numpy() / bin_m) * bin_m
    med = pd.Series(aux[C.POS_LAT].to_numpy()).groupby(b).median()
    med = med[pd.Series(b).value_counts().reindex(med.index) >= 10]
    if med.empty:
        return fallback
    observed = np.interp(geometry.s, med.index.to_numpy(dtype=float), med.to_numpy(dtype=float))
    near = (geometry.s >= med.index.min() - bin_m) & (geometry.s <= med.index.max() + bin_m)
    return np.where(near, observed, fallback)


def geometry_from_labels(
    df: TrackFrame,
    label_col: str,
    exclude: npt.NDArray[np.bool_],
    zones: Iterable[AuxLaneZone] | None,
    bin_m: float = 10.0,
    smooth_sigma_m: float = 30.0,
    min_points: int = 20,
    sigma_floor_m: float = 0.4,
    lanes: list[int] | None = None,
    aux_fallback: bool = True,
) -> LaneGeometry:
    """Re-estimate the lane geometry from labelled points (update step of ``em_lane_assignment``).

    Per lane: median ``d`` per ``bin_m`` bin of the points with that label outside ``exclude``; a lane exists in a
    bin only with at least ``min_points`` points; the profile is smoothed with a Gaussian of ``smooth_sigma_m``. A
    lane without any such bin but with at least ``min_points`` points in total gets a constant centre at its median
    (a sparsely used lane must not disappear). ``sigma_k`` as in ``estimate_sigma``.

    Args:
        df: Samples with ``pos_lon``, ``pos_lat`` and ``label_col``.
        label_col: Column of the lane labels.
        exclude: Per row of ``df``: leave the sample out (lane changes and excursions).
        zones: ``AuxLaneZone`` intervals; None or empty for none.
        bin_m: Bin length along ``pos_lon`` [m].
        smooth_sigma_m: Standard deviation of the Gaussian smoothing along ``pos_lon`` [m].
        min_points: Minimum number of samples of a lane per bin.
        sigma_floor_m: Minimum lateral spread [m].
        lanes: Lanes to estimate; None (or empty) uses all labels >= 0 in ``df``. Lanes without a centre anywhere
            are dropped.
        aux_fallback: If True and zones are given, an auxiliary lane without samples gets a centre one lane width
            right of lane 1 (lane width: median distance of lanes 1 and 2, else 3.75 m).

    Returns:
        The lane geometry on bin centres covering the ``pos_lon`` range of ``df``.
    """
    s_all = df[C.POS_LON].to_numpy(dtype=float)
    d_all = df[C.POS_LAT].to_numpy(dtype=float)
    labels = df[label_col].to_numpy()
    edges_lo = np.floor(np.nanmin(s_all) / bin_m) * bin_m
    n_bins = int(np.ceil((np.nanmax(s_all) - edges_lo) / bin_m)) + 1
    s = edges_lo + (np.arange(n_bins) + 0.5) * bin_m
    lanes = lanes or sorted(int(x) for x in np.unique(labels) if x >= C.AUX_LANE)
    centers = {}
    for lane in lanes:
        m = (labels == lane) & ~exclude
        prof = np.full(n_bins, np.nan)
        if m.sum():
            b = ((s_all[m] - edges_lo) // bin_m).astype(int)
            g = pd.Series(d_all[m]).groupby(b)
            med, cnt = g.median(), g.size()
            ok = cnt[cnt >= min_points].index
            prof[ok.to_numpy()] = med.loc[ok].to_numpy()
        prof = _smooth_profile(prof, smooth_sigma_m / bin_m)
        if np.isnan(prof).all() and m.sum() >= min_points:
            # A sparsely used lane (no bin with enough points) keeps a constant centre at its median.
            prof = np.full(n_bins, float(np.median(d_all[m])))
        centers[lane] = prof
    centers = {k: v for k, v in centers.items() if (~np.isnan(v)).any()}
    geometry = LaneGeometry(s=s, centers=centers, sigma={}, zones=list(zones or []),
                            lat_range=(float(np.nanmin(d_all)), float(np.nanmax(d_all))))  # fmt: skip
    if aux_fallback and zones and C.AUX_LANE not in centers and C.FIRST_MAIN_LANE in centers:
        # The auxiliary lane must exist as a state inside its zones even when Step 4 gave it (almost) no
        # points (short zones at the end of a section): centre one lane width right of lane 1.
        c1 = geometry.center_at(C.FIRST_MAIN_LANE, s)
        width = (
            np.nanmedian(geometry.center_at(C.FIRST_MAIN_LANE + 1, s) - c1)
            if C.FIRST_MAIN_LANE + 1 in centers
            else 3.75
        )
        geometry.centers[C.AUX_LANE] = c1 - width
    geometry.sigma = estimate_sigma(df, geometry, label_col, exclude, sigma_floor_m)
    return geometry


# =============================================================================
# Model terms
# =============================================================================
#: Allowed values of the ``floor`` option of ``emission_logprob``.
EMISSION_FLOORS = ("relative", "uniform")


def emission_logprob(
    d: FloatArray,
    s: FloatArray,
    geometry: LaneGeometry,
    lanes: Sequence[int],
    epsilon: float,
    floor: Literal["relative", "uniform"] = "relative",
) -> FloatArray:
    """Return ``log p(d | k)`` for every sample and lane: Gaussian around ``c_k(s)`` with an outlier floor.

    ``floor = "uniform"`` (the specification):
    ``p(d | k) = (1 - epsilon) * N(d; c_k(s), sigma_k^2) + epsilon * U`` with
    ``U`` uniform over the observed lateral range.

    ``floor = "relative"`` (default): ``p(d | k) = (1 - epsilon) * N_k +
    epsilon * max_j N_j``. Both bound the influence of a single sample (no
    lane can be worse than the best lane by more than ``log(1/epsilon)``),
    but the uniform floor also flattens the emission *between* two lanes:
    with sigma = 0.2 m and epsilon = 1e-3 both Gaussians sit on the floor in
    the middle 1.9 m between two centres 3.75 m apart, so the decoded
    crossing can fall anywhere in that band. The relative floor keeps
    "the closest lane wins" there.

    Lane 0 outside the auxiliary-lane zones (and lanes without a centre)
    get ``log p = NEG_INF``.

    Args:
        d: Lateral positions [m].
        s: Longitudinal positions [m], same length.
        geometry: Lane geometry (lanes without a ``sigma`` use 0.5 m).
        lanes: Lane IDs of the states, in increasing order.
        epsilon: Weight of the outlier floor, in ``(0, 1)``.
        floor: ``"relative"`` or ``"uniform"`` (see above).

    Returns:
        Log-probabilities, shape ``(len(d), len(lanes))``.

    Raises:
        ValueError: If ``floor`` is not one of ``EMISSION_FLOORS``.
    """
    if floor not in EMISSION_FLOORS:
        raise ValueError(f"floor must be one of {EMISSION_FLOORS}, got {floor!r}")
    log_n = np.full((len(d), len(lanes)), NEG_INF)
    in_zone = geometry.in_zone(s) if C.AUX_LANE in lanes else None
    for j, lane in enumerate(lanes):
        if lane not in geometry.centers:
            continue
        sig = geometry.sigma.get(lane, 0.5)
        z = (d - geometry.center_at(lane, s)) / sig
        val = -0.5 * z * z - np.log(sig * np.sqrt(2 * np.pi))
        val = np.where(np.isnan(val), NEG_INF, val)
        if lane == C.AUX_LANE:
            val = np.where(in_zone, val, NEG_INF)  # type: ignore[arg-type]  # in_zone is set when lane 0 is a state
        log_n[:, j] = val
    valid = log_n > NEG_INF / 2
    if floor == "uniform":
        lo, hi = geometry.lat_range
        log_floor = np.log(epsilon) - np.log(max(hi - lo, 1.0))
        out = np.logaddexp(np.log1p(-epsilon) + log_n, log_floor)
    else:
        best = np.max(log_n, axis=1, keepdims=True)
        out = np.logaddexp(np.log1p(-epsilon) + log_n, np.log(epsilon) + best)
    return np.where(valid, out, NEG_INF)


def transition_logprobs(dt_s: npt.ArrayLike, event_dir: npt.NDArray[np.integer[Any]], n_states: int,
                        rate_in_event: float, rate_background: float) -> tuple[FloatArray, FloatArray, FloatArray]:  # fmt: skip  # noqa: E501
    """Return the log transition probabilities for the steps of one track (tridiagonal: stay, up, down).

    A rate ``r`` per second becomes the probability ``p = 1 - exp(-r * dt)`` per step.

    Args:
        dt_s: Time steps [s] (length T-1).
        event_dir: Direction of a detector interval at the *arrival* sample of each step: +1 (left, higher lane
            index), -1, or 0 (none).
        n_states: Number of states (lanes, in increasing order).
        rate_in_event: Rate [1/s] of a switch towards the detected side inside a detector interval.
        rate_background: Rate [1/s] of any other switch.

    Returns:
        ``(log_up, log_down, log_stay)``, each of shape (T-1, n_states): from state ``k`` to ``k+1``, to ``k-1`` and
        staying (``-inf`` up from the top state and down from the bottom state).
    """
    dt = np.maximum(np.asarray(dt_s, dtype=float), 0.0)[:, None]
    rate_up = np.where(event_dir[:, None] > 0, rate_in_event, rate_background)
    rate_down = np.where(event_dir[:, None] < 0, rate_in_event, rate_background)
    p_up = -np.expm1(-rate_up * dt) * np.ones((1, n_states))
    p_down = -np.expm1(-rate_down * dt) * np.ones((1, n_states))
    p_up[:, -1] = 0.0
    p_down[:, 0] = 0.0
    p_stay = np.clip(1.0 - p_up - p_down, PROB_FLOOR, 1.0)
    with np.errstate(divide="ignore"):
        return np.log(p_up), np.log(p_down), np.log(p_stay)


def transition_tables(
    dt_s: npt.ArrayLike, event_dir: npt.ArrayLike, n_states: int, rate_in_event: float, rate_background: float
) -> tuple[
    npt.NDArray[np.intp], FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray
]:  # fmt: skip
    """Return the transition probabilities as small tables plus a key per step.

    ``dt`` and the detector direction take only a few distinct values, so
    the probabilities are computed once per distinct (dt, direction) pair
    (``dt`` rounded to microseconds). Key 0 is reserved for padding (stay
    with probability 1).

    Args:
        dt_s: Time steps [s] (length T-1).
        event_dir: Detector direction at the arrival sample of each step (+1, -1 or 0).
        n_states: Number of states K.
        rate_in_event: Rate [1/s] of a switch towards the detected side inside a detector interval.
        rate_background: Rate [1/s] of any other switch.

    Returns:
        ``(keys, log_up, log_down, log_stay, p_up, p_down, p_stay)``: ``keys`` (T-1,) index into the tables;
        tables (n_keys, K) with the (log-)probabilities from state k to k+1, to k-1 and of staying.
    """
    dt_us = np.round(np.maximum(np.asarray(dt_s, dtype=float), 0.0) * 1e6).astype(np.int64)
    combined = dt_us * 3 + (np.asarray(event_dir, dtype=np.int64) + 1)  # one integer per (dt, direction)
    inverse, uniq = pd.factorize(combined)
    up, down, stay = transition_logprobs((uniq // 3) / 1e6, uniq % 3 - 1, n_states, rate_in_event, rate_background)
    pad_log = (np.full((1, n_states), NEG_INF), np.full((1, n_states), NEG_INF), np.zeros((1, n_states)))
    log_up, log_down, log_stay = (np.vstack([p, t]) for p, t in zip(pad_log, (up, down, stay)))
    with np.errstate(under="ignore"):
        p_up, p_down, p_stay = np.exp(log_up), np.exp(log_down), np.exp(log_stay)
    return inverse.ravel() + 1, log_up, log_down, log_stay, p_up, p_down, p_stay


# =============================================================================
# Batched Viterbi and forward-backward (log space)
# =============================================================================
def _pad(arrays: Sequence[FloatArray], width: int, fill: float) -> FloatArray:
    """Stack arrays of different length into a (N, T_max, width) array padded with ``fill``."""
    t_max = max(len(a) for a in arrays)
    out = np.full((len(arrays), t_max, width), fill)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
    return out


def viterbi_batch(
    log_e: FloatArray, stay: FloatArray, from_below: FloatArray, from_above: FloatArray
) -> npt.NDArray[np.int64]:
    """Return the most probable state sequence of every track in a padded batch (time-major arrays).

    The arrays are time-major, (T, N, K), so that every step of the time
    recursion reads one contiguous block of memory.

    Args:
        log_e: (T, N, K) emission log-probabilities (0 beyond a track's end).
        stay: (T-1, N, K) log-probability of staying in state k at the step t -> t+1 (0 beyond a track's end).
        from_below: (T-1, N, K) log-probability of arriving in k from k-1.
        from_above: (T-1, N, K) log-probability of arriving in k from k+1 (both ``NEG_INF`` beyond a track's end).

    Returns:
        (N, T) state indices; beyond a track's length the last state repeats.
    """
    t_max, n, k = log_e.shape
    delta_p = np.full((n, k + 2), NEG_INF)
    delta = delta_p[:, 1:-1]
    delta[:] = log_e[0]
    back = np.zeros((t_max, n, k), dtype=np.int8)
    a = np.empty((n, k))
    b = np.empty((n, k))
    c = np.empty((n, k))
    for t in range(1, t_max):
        np.add(delta, stay[t - 1], out=a)
        np.add(delta_p[:, :-2], from_below[t - 1], out=b)
        np.add(delta_p[:, 2:], from_above[t - 1], out=c)
        choice = back[t]
        np.greater(b, a, out=choice, casting="unsafe")
        np.maximum(a, b, out=a)
        choice[c > a] = 2
        np.maximum(a, c, out=a)
        np.add(a, log_e[t], out=delta)
    offset = np.array([0, -1, 1], dtype=np.int64)
    path = np.zeros((t_max, n), dtype=np.int64)
    path[-1] = np.argmax(delta, axis=1)
    rows = np.arange(n)
    for t in range(t_max - 1, 0, -1):
        path[t - 1] = path[t] + offset[back[t, rows, path[t]]]
    return path.T


def forward_backward_batch(log_e: FloatArray, stay: FloatArray, from_below: FloatArray, from_above: FloatArray,
                           lengths: npt.NDArray[np.int_], renorm_every: int = 16) -> FloatArray:  # fmt: skip
    """Return the posteriors ``P(state_t = k | all samples)`` for a padded batch (time-major arrays).

    Same transition arrays as ``viterbi_batch`` but as *probabilities*.
    Runs in probability space with periodic normalisation (the standard
    *scaled* forward-backward, numerically equivalent to the log-space
    recursion): emissions are exponentiated after subtracting their
    per-sample maximum, so per step the total mass shrinks by at most the
    emission floor; normalising every ``renorm_every`` steps keeps it far
    above the float64 limit.

    Args:
        log_e: (T, N, K) emission log-probabilities.
        stay: (T-1, N, K) probability of staying in state k.
        from_below: (T-1, N, K) probability of arriving in k from k-1.
        from_above: (T-1, N, K) probability of arriving in k from k+1.
        lengths: (N,) number of valid samples per track.
        renorm_every: Normalisation interval in steps.

    Returns:
        (N, T, K) posteriors; padded samples repeat the last valid one.
    """
    t_max, n, k = log_e.shape
    e = np.exp(log_e - np.max(log_e, axis=2, keepdims=True))
    alpha = np.empty((t_max, n, k))
    alpha[0] = e[0] / e[0].sum(axis=1, keepdims=True)
    tmp = np.empty((n, max(k - 1, 1)))
    for t in range(1, t_max):
        prev, cur = alpha[t - 1], alpha[t]
        np.multiply(prev, stay[t - 1], out=cur)
        if k > 1:
            np.multiply(prev[:, :-1], from_below[t - 1, :, 1:], out=tmp)
            cur[:, 1:] += tmp
            np.multiply(prev[:, 1:], from_above[t - 1, :, :-1], out=tmp)
            cur[:, :-1] += tmp
        cur *= e[t]
        if t % renorm_every == 0:
            cur /= cur.sum(axis=1, keepdims=True) + PROB_FLOOR
    post = alpha  # overwritten in place from the end
    post[-1] /= post[-1].sum(axis=1, keepdims=True) + PROB_FLOOR
    beta = np.ones((n, k))
    w = np.empty((n, k))
    nb = np.empty((n, k))
    for t in range(t_max - 2, -1, -1):
        np.multiply(e[t + 1], beta, out=w)
        np.multiply(stay[t], w, out=nb)
        if k > 1:
            # beta_t(j) += P(j -> j+1) * w(j+1) = from_below[t, j+1] * w(j+1); likewise downwards.
            np.multiply(from_below[t, :, 1:], w[:, 1:], out=tmp)
            nb[:, :-1] += tmp
            np.multiply(from_above[t, :, :-1], w[:, :-1], out=tmp)
            nb[:, 1:] += tmp
        if t % renorm_every == 0:
            nb /= nb.sum(axis=1, keepdims=True) + PROB_FLOOR
        beta, nb = nb, beta
        g = post[t]
        g *= beta
        g /= g.sum(axis=1, keepdims=True) + PROB_FLOOR
    post = post.transpose(1, 0, 2)
    for i, length in enumerate(lengths):
        post[i, length:] = post[i, length - 1]
    return post


# =============================================================================
# Per-vehicle decoding and events
# =============================================================================
@dataclass
class HmmParams:
    """Model parameters (see ``config.HmmConfig``).

    Attributes:
        rate_in_event: Rate [1/s] of a lane switch towards the detected side inside a detector interval.
        rate_background: Rate [1/s] of any other lane switch.
        sigma_floor_m: Minimum lateral spread of a lane [m].
        epsilon: Weight of the outlier floor of the emission.
        emission_floor: ``"relative"`` or ``"uniform"`` (``emission_logprob``).
        merge_gap_s: Detector intervals less than this apart [s] count as one manoeuvre.
        max_dwell_s: Maximum time [s] in the other lane for an A -> B -> A over joined intervals to be collapsed.
        aux_lane_fallback: Give the auxiliary lane a fallback centre when it has no samples
            (``geometry_from_labels``).
        batch_samples: Maximum number of samples decoded in one padded batch.
    """

    rate_in_event: float = 2.0
    rate_background: float = 1e-3
    sigma_floor_m: float = 0.4
    epsilon: float = 1e-3
    emission_floor: Literal["relative", "uniform"] = "relative"
    merge_gap_s: float = 1.0
    max_dwell_s: float = 2.0
    aux_lane_fallback: bool = True
    batch_samples: int = 2_000_000


def _event_direction(times: npt.NDArray[np.datetime64], intervals: EventFrame) -> npt.NDArray[np.int8]:
    """Return per sample the detector direction (+1/-1) if inside an interval, else 0 (later intervals win)."""
    out = np.zeros(len(times), dtype=np.int8)
    t0, t1 = _interval_bounds(intervals)
    for a, b, d in zip(t0, t1, intervals["lc_direction"].to_numpy() if len(intervals) else []):
        out[(times >= a) & (times <= b)] = int(d)
    return out


def _interval_bounds(
    intervals: EventFrame,
) -> tuple[npt.NDArray[np.datetime64], npt.NDArray[np.datetime64]]:
    """Return ``time_start`` and ``time_end`` of the detector intervals as datetime64 arrays at microsecond resolution.

    Microseconds, not nanoseconds: the published results converted each bound with ``np.datetime64(Timestamp)``,
    which truncates to microseconds, so at frame rates such as 29.97 Hz the sample at the end of an interval lay
    outside it. Kept for bit-identical results.
    """
    if len(intervals) == 0:
        return np.array([], dtype="datetime64[us]"), np.array([], dtype="datetime64[us]")
    return (np.asarray(intervals["time_start"].to_numpy(), dtype="datetime64[ns]").astype("datetime64[us]"),
            np.asarray(intervals["time_end"].to_numpy(), dtype="datetime64[ns]").astype("datetime64[us]"))  # fmt: skip


def _filtered_lateral_velocity(t_s: FloatArray, lat: FloatArray, median_kernel_sec: float, sewma_halfwidth_sec: float,
                               sewma_width_sec: float) -> FloatArray:  # fmt: skip
    """Return the detector's smoothed lateral velocity [m/s] (median filter + SEWMA); zeros below 3 samples."""
    if len(t_s) < 3:
        return np.zeros(len(t_s))
    dt = float(np.median(np.diff(t_s)))
    v = np.gradient(lat, t_s)
    k = _odd_samples(median_kernel_sec, dt)
    v = medfilt(v, kernel_size=k) if k > 1 else v
    nominal_dt = 1.0 / round(1.0 / dt, 2)
    halfwidth = max(0, int(round(sewma_halfwidth_sec / dt)))
    return sewma_filter(v, alpha=sewma_alpha(sewma_width_sec, nominal_dt), window_size=halfwidth)


def decode_tracks(
    tracks: Sequence[Mapping[str, Any]],  # Any: the per-track arrays
    geometry: LaneGeometry,
    params: HmmParams,
    penalties: Mapping[int, FloatArray] | None = None,
) -> list[dict[str, Any]]:  # Any: arrays of lanes and posteriors
    """Return the Viterbi path and the posteriors for a list of tracks.

    Tracks are decoded in padded batches of similar length (at most ``params.batch_samples`` samples per batch).

    Args:
        tracks: One dict per track with ``t_s`` [s], ``s`` [m], ``d`` [m] and ``event_dir`` (per sample, see
            ``_event_direction``).
        geometry: Lane geometry.
        params: Model parameters.
        penalties: ``{track index: (n_samples, K) array}`` added to the emission log-probabilities (conflict
            penalties of ``resolve_conflicts_hmm``); None for none.

    Returns:
        One dict per track, in the order of ``tracks``, with ``lanes`` (decoded lane IDs), ``confidence``
        (posterior of the decoded lane) and ``margin`` (best minus second-best posterior; 1 with a single lane).
    """
    lanes = geometry.lanes
    k = len(lanes)
    lane_ids = np.asarray(lanes)
    order = np.argsort([len(tr["d"]) for tr in tracks])
    results: list[dict[str, Any]] = [None] * len(tracks)  # type: ignore[list-item]  # every slot is filled below
    start = 0
    while start < len(order):
        # Batches of similar length keep the padding small.
        end, total = start, 0
        while end < len(order) and (total + len(tracks[order[end]]["d"]) <= params.batch_samples or end == start):
            total += len(tracks[order[end]]["d"])
            end += 1
        batch = order[start:end]
        lengths: npt.NDArray[np.int_] = np.asarray([len(tracks[i]["d"]) for i in batch])  # type: ignore[assignment]  # numpy stubs infer float64
        t_max = int(lengths.max())
        nb = len(batch)
        # All samples of the batch in one go (vectorised emissions and transitions), then scattered
        # into the padded (N, T, K) arrays.
        d_all = np.concatenate([tracks[i]["d"] for i in batch])
        s_all = np.concatenate([tracks[i]["s"] for i in batch])
        e_all = emission_logprob(d_all, s_all, geometry, lanes, params.epsilon, params.emission_floor)
        dt_all = np.concatenate([np.diff(tracks[i]["t_s"]) for i in batch])
        ev_all = np.concatenate([tracks[i]["event_dir"][1:] for i in batch])
        keys_all, log_up, log_down, log_stay, p_up, p_down, p_stay = transition_tables(
            dt_all, ev_all, k, params.rate_in_event, params.rate_background
        )
        row = np.repeat(np.arange(nb), lengths)
        col = np.concatenate([np.arange(n) for n in lengths])
        e_pad = np.zeros((t_max, nb, k))  # time-major
        e_pad[col, row] = e_all
        if penalties:
            for j, i in enumerate(batch):
                if i in penalties:
                    e_pad[: lengths[j], j] += penalties[i]
        keys = np.zeros((max(t_max - 1, 1), nb), dtype=np.int64)
        row_t = np.repeat(np.arange(nb), lengths - 1)
        col_t = np.concatenate([np.arange(n - 1) for n in lengths])
        keys[col_t, row_t] = keys_all
        # Arrival tables aligned with the target state (from k-1 upwards, from k+1 downwards).
        arr_up_log = np.full_like(log_up, NEG_INF)
        arr_up_log[:, 1:] = log_up[:, :-1]
        arr_down_log = np.full_like(log_down, NEG_INF)
        arr_down_log[:, :-1] = log_down[:, 1:]
        path = viterbi_batch(e_pad, log_stay[keys], arr_up_log[keys], arr_down_log[keys])
        arr_up_p = np.zeros_like(p_up)
        arr_up_p[:, 1:] = p_up[:, :-1]
        arr_down_p = np.zeros_like(p_down)
        arr_down_p[:, :-1] = p_down[:, 1:]
        post = forward_backward_batch(e_pad, p_stay[keys], arr_up_p[keys], arr_down_p[keys], lengths)
        # Confidence (posterior of the decoded state) and margin (best minus second best), whole batch at once.
        conf_all = np.take_along_axis(post, path[:, :, None], axis=2)[:, :, 0]
        if k > 1:
            two = np.partition(post, k - 2, axis=2)[:, :, k - 2 :]
            margin_all = two.max(axis=2) - two.min(axis=2)
        else:
            margin_all = np.ones(path.shape)
        for j, i in enumerate(batch):
            n = lengths[j]
            results[i] = {"lanes": lane_ids[path[j, :n]], "confidence": conf_all[j, :n], "margin": margin_all[j, :n]}
        start = end
    return results


def _manoeuvre_windows(intervals: EventFrame, merge_gap_s: float) -> list[list[Any]]:  # Any: datetime64 and int
    """Return ``[start, end, n]`` of the detector intervals of one vehicle, joining those < ``merge_gap_s`` apart.

    The detector often splits an excursion into the move out and the move
    back (two intervals of opposite direction a fraction of a second apart);
    joined, they form one manoeuvre for the A -> B -> A rule.
    """
    windows: list[list[Any]] = []  # Any: datetime64 bounds and the interval count
    gap = np.timedelta64(int(merge_gap_s * C.NS_PER_S), "ns")
    for t0, t1 in zip(*_interval_bounds(intervals.sort_values("time_start"))):
        if windows and t0 - windows[-1][1] <= gap:
            windows[-1][1] = max(windows[-1][1], t1)
            windows[-1][2] += 1
        else:
            windows.append([t0, t1, 1])
    return windows


def _collapse_returns(lanes: npt.NDArray[np.int_], times: npt.NDArray[np.datetime64], intervals: EventFrame,
                      merge_gap_s: float = 1.0, max_dwell_s: float = 2.0) -> npt.NDArray[np.int_]:  # fmt: skip
    """Collapse A -> B -> A inside one manoeuvre window to A.

    Inside a single detector interval always (as specified). In a window of
    several joined intervals only if the vehicle spends at most
    ``max_dwell_s`` in the other lane: a lane change, a few seconds in the
    new lane and a change back is not an excursion.
    """
    lanes = lanes.copy()
    for t0, t1, n_iv in _manoeuvre_windows(intervals, merge_gap_s):
        idx = np.flatnonzero((times >= t0) & (times <= t1))
        if len(idx) == 0:
            continue
        before = lanes[max(idx[0] - 1, 0)]
        after = lanes[min(idx[-1] + 1, len(lanes) - 1)]
        other = idx[lanes[idx] != before]
        if before != after or len(other) == 0:
            continue
        if n_iv > 1:
            dwell = (times[other[-1]] - times[other[0]]) / np.timedelta64(1, "s")
            if dwell > max_dwell_s:
                continue
        lanes[idx] = before
    return lanes


def vehicle_events(
    vid: object,
    times: npt.NDArray[np.datetime64],
    lat: FloatArray,
    lanes: npt.NDArray[np.int_],
    intervals: EventFrame,
    v_lat: FloatArray,
    threshold_mps: float,
) -> list[dict[Hashable, Any]]:  # Any: event values (ids, times, lanes, floats, text)
    """Derive the lane-change and excursion events of one vehicle from its decoded lanes (see the module docstring).

    Args:
        vid: Vehicle ID.
        times: Sample times (datetime64, time-zone naive).
        lat: Lateral positions [m].
        lanes: Decoded lane per sample.
        intervals: The vehicle's detector intervals (``detect_lane_changes`` columns).
        v_lat: Smoothed lateral velocity [m/s] (``_filtered_lateral_velocity``).
        threshold_mps: Detector threshold [m/s] that bounds a lane change outside detector intervals.

    Returns:
        One dict per lane change (``event_type`` ``"lane_change"``, the interval's columns if the change lies in a
        detector interval, ``detected_by`` ``"detector+hmm"`` or ``"hmm"``) and per unused interval
        (``"lateral_excursion"``, ``detected_by`` ``"detector"``), with ``time_cross``, ``lane_before``,
        ``lane_after`` and ``max_lateral_offset_m`` [m] (excursions: the largest offset from the interval's first
        sample).
    """
    events = []
    change = np.flatnonzero(lanes[1:] != lanes[:-1]) + 1
    used = set()
    iv_start, iv_end = _interval_bounds(intervals)
    for i in change:
        t_cross = times[i]
        direction = int(np.sign(lanes[i] - lanes[i - 1]))
        inside = np.flatnonzero((iv_start <= t_cross) & (t_cross <= iv_end))
        hit = int(inside[0]) if len(inside) else None
        if hit is not None:
            row = intervals.iloc[hit]
            used.add(hit)
            rec = row.to_dict()
            rec.update(detected_by="detector+hmm")
        else:
            lo = i
            while lo > 0 and abs(v_lat[lo - 1]) >= threshold_mps:
                lo -= 1
            hi = i
            while hi < len(times) - 1 and abs(v_lat[hi + 1]) >= threshold_mps:
                hi += 1
            rec = {C.ID: vid, "lc_direction": direction, "time_start": times[lo], "time_lc": t_cross,
                   "time_end": times[hi], "detected_by": "hmm"}  # fmt: skip
            rec["duration_sec"] = (times[hi] - times[lo]) / np.timedelta64(1, "s")
        rec.update(
            event_type=EVENT_LANE_CHANGE,
            time_cross=t_cross,
            lane_before=int(lanes[i - 1]),
            lane_after=int(lanes[i]),
            max_lateral_offset_m=np.nan,
            lc_direction=direction,
        )
        events.append(rec)
    for j in range(len(intervals)):
        if j in used:
            continue
        idx = np.flatnonzero((times >= iv_start[j]) & (times <= iv_end[j]))
        rec = intervals.iloc[j].to_dict()
        lane = int(lanes[idx[0]]) if len(idx) else -1
        offset = np.nan
        if len(idx):
            dev = lat[idx] - lat[idx[0]]
            offset = float(dev[np.argmax(np.abs(dev))])
        rec.update(event_type=EVENT_LATERAL_EXCURSION, time_cross=pd.NaT, lane_before=lane, lane_after=lane,
                   max_lateral_offset_m=offset, detected_by="detector")  # fmt: skip
        events.append(rec)
    return events


def interval_mask(df: TrackFrame, intervals: EventFrame | None) -> npt.NDArray[np.bool_]:
    """Return per row of ``df`` (any order) whether it lies inside a detector interval of its vehicle.

    Args:
        df: Samples with ``id`` and ``datum``.
        intervals: Detector intervals with ``id``, ``time_start`` and ``time_end``; None or empty for none.

    Returns:
        Boolean mask, one entry per row of ``df`` (time zones are dropped before comparing).
    """
    mask = np.zeros(len(df), dtype=bool)
    if intervals is None or not len(intervals):
        return mask
    times: Any = df[C.TIME]  # Any: the time Series, then its datetime64 array
    if times.dt.tz is not None:
        times = times.dt.tz_localize(None)
    times = times.to_numpy()
    ids = df[C.ID].to_numpy()
    row: Any  # Any: itertuples row (pandas-stubs type the fields as Scalar)
    for row in intervals.itertuples(index=False):
        t0, t1 = pd.Timestamp(row.time_start), pd.Timestamp(row.time_end)
        if t0.tzinfo is not None:
            t0, t1 = t0.tz_localize(None), t1.tz_localize(None)
        mask |= (ids == getattr(row, C.ID)) & (times >= np.datetime64(t0)) & (times <= np.datetime64(t1))
    return mask


def _track_arrays(df_veh: TrackFrame) -> dict[str, Any]:  # Any: datetime64 and float arrays
    """Return the arrays of one vehicle: ``times``, ``t_s`` [s] since its first sample, ``s`` and ``d`` [m]."""
    times = df_veh[C.TIME].to_numpy()
    t_s = (times - times[0]) / np.timedelta64(1, "s")
    return {
        "times": times,
        "t_s": t_s.astype(float),
        "s": df_veh[C.POS_LON].to_numpy(dtype=float),
        "d": df_veh[C.POS_LAT].to_numpy(dtype=float),
    }


def assign_lanes_hmm(
    df: TrackFrame,
    intervals: EventFrame,
    geometry: LaneGeometry,
    params: HmmParams,
    threshold_mps: float = 0.1,
    median_kernel_sec: float = 0.167,
    sewma_halfwidth_sec: float = 0.5,
    sewma_width_sec: float = C.SEWMA_WIDTH_DEFAULT_SEC,
    penalties: Mapping[Hashable, FloatArray] | None = None,
) -> tuple[TrackFrame, EventFrame]:
    """Decode the lanes of all vehicles with the HMM and derive the events.

    Args:
        df: One direction at the native rate after Step 4 (``id``, ``datum``, ``pos_lon``, ``pos_lat``).
        intervals: Detector intervals (``detect_lane_changes``: ``id``, ``time_start``, ``time_lc``,
            ``time_end``, ``lc_direction``, ...).
        geometry: Lane geometry (``geometry_from_tracker`` / ``geometry_from_labels``).
        params: Model parameters.
        threshold_mps: Detector threshold [m/s], used to find start and end of lane changes the detector missed.
        median_kernel_sec: Width of the detector's median filter [s].
        sewma_halfwidth_sec: Half-width of the detector's SEWMA kernel [s].
        sewma_width_sec: Width of the detector's SEWMA kernel [s].
        penalties: ``{vehicle id: (n_samples, K) array}`` of extra emission log-probabilities (conflict penalties
            of ``resolve_conflicts_hmm``), in the sample order of the vehicle sorted by time; None for none.

    Returns:
        ``(df_out, events)``: ``df`` sorted by (id, datum) with a fresh index and the columns ``lane_fixed``,
        ``lane_confidence``, ``lane_posterior_margin``, ``is_changing_lane``, ``is_lateral_excursion`` (all
        unassigned / NaN / False if ``df`` is empty or the geometry has no lane); and the event table (one row
        per lane change or excursion, columns as in the heuristic ``apply_lane_correction`` plus
        ``detected_by``), sorted by ``id`` and ``time_start``.
    """
    df = df.sort_values([C.ID, C.TIME]).reset_index(drop=True)
    if df.empty or not geometry.lanes:
        out = df.assign(**{C.LANE_FIXED: C.UNASSIGNED_LANE, C.LANE_CONFIDENCE: np.nan,
                           C.LANE_POSTERIOR_MARGIN: np.nan, C.IS_CHANGING_LANE: False,
                           C.IS_LATERAL_EXCURSION: False})  # fmt: skip
        return out, pd.DataFrame()
    tz = df[C.TIME].dt.tz
    if tz is not None:
        df[C.TIME] = df[C.TIME].dt.tz_localize(None)
    if len(intervals) and pd.api.types.is_datetime64_any_dtype(intervals["time_start"]):
        intervals = intervals.copy()
        for col in ("time_start", "time_lc", "time_end"):
            if col in intervals and intervals[col].dt.tz is not None:
                intervals[col] = intervals[col].dt.tz_localize(None)
    by_vehicle = {vid: g for vid, g in intervals.groupby(C.ID)} if len(intervals) else {}

    groups = list(df.groupby(C.ID, sort=True))
    tracks, vids = [], []
    for vid, g in groups:
        tr = _track_arrays(g)
        tr["event_dir"] = _event_direction(tr["times"], by_vehicle.get(vid, intervals.iloc[0:0]))
        tracks.append(tr)
        vids.append(vid)
    pen = {i: penalties[v] for i, v in enumerate(vids) if penalties and v in penalties}
    decoded = decode_tracks(tracks, geometry, params, pen)

    lane_fixed = np.empty(len(df), dtype=np.int64)
    conf = np.empty(len(df))
    margin = np.empty(len(df))
    changing = np.zeros(len(df), dtype=bool)
    excursion = np.zeros(len(df), dtype=bool)
    all_events: list[dict[Hashable, Any]] = []  # Any: event values
    events: Any  # Any: the event dicts of one vehicle in the loop, then the event table
    pos = 0
    for (vid, g), tr, res in zip(groups, tracks, decoded):
        n = len(g)
        veh_iv = by_vehicle.get(vid, intervals.iloc[0:0]).sort_values("time_start") if len(intervals) else intervals
        lanes = (
            _collapse_returns(res["lanes"], tr["times"], veh_iv, params.merge_gap_s, params.max_dwell_s)
            if len(veh_iv)
            else res["lanes"]  # noqa: E501
        )
        v_lat = _filtered_lateral_velocity(tr["t_s"], tr["d"], median_kernel_sec, sewma_halfwidth_sec,
                                           sewma_width_sec)  # fmt: skip
        events = vehicle_events(vid, tr["times"], tr["d"], lanes, veh_iv, v_lat, threshold_mps)
        for ev in events:
            window = (tr["times"] >= np.datetime64(ev["time_start"])) & (tr["times"] <= np.datetime64(ev["time_end"]))
            if ev["event_type"] == EVENT_LANE_CHANGE:
                changing[pos : pos + n] |= window
            else:
                excursion[pos : pos + n] |= window
        all_events.extend(events)
        lane_fixed[pos : pos + n] = lanes
        conf[pos : pos + n] = res["confidence"]
        margin[pos : pos + n] = res["margin"]
        pos += n
    df[C.LANE_FIXED] = lane_fixed
    df[C.LANE_CONFIDENCE] = conf
    df[C.LANE_POSTERIOR_MARGIN] = margin
    df[C.IS_CHANGING_LANE] = changing
    df[C.IS_LATERAL_EXCURSION] = excursion & ~changing
    if tz is not None:
        df[C.TIME] = df[C.TIME].dt.tz_localize(tz)
    events = pd.DataFrame(all_events)
    if len(events):
        for col in ("time_start", "time_lc", "time_end", "time_cross"):
            if col in events:
                events[col] = pd.to_datetime(events[col])
                if tz is not None:
                    events[col] = events[col].dt.tz_localize(tz)
        events = events.sort_values([C.ID, "time_start"]).reset_index(drop=True)
    return df, events


# =============================================================================
# Space-time feasibility across vehicles and alternating estimation (EM)
# =============================================================================
def find_conflicts(
    df: TrackFrame, margin_m: float, default_length_m: float = C.DEFAULT_VEHICLE_LENGTH_M
) -> pd.DataFrame:
    """Find pairs of rows in the same lane at the same time whose vehicles overlap longitudinally.

    Two vehicles conflict if ``|s1 - s2| < (L1 + L2) / 2 + margin_m``
    (centre positions). Only neighbours in ``pos_lon`` order within one
    (time, lane) group are compared; unassigned rows (``lane_fixed`` -1) are
    ignored.

    Args:
        df: Samples with ``id``, ``datum``, ``lane_fixed``, ``pos_lon`` and optionally ``length`` [m].
        margin_m: Extra longitudinal margin [m].
        default_length_m: Vehicle length [m] where ``length`` is missing.

    Returns:
        One row per conflict with ``row_a``, ``row_b`` (index labels of ``df``, ``row_a`` behind), ``id_a``,
        ``id_b`` and ``time``.
    """
    d = df[[C.ID, C.TIME, C.LANE_FIXED, C.POS_LON]].copy()
    d["_len"] = df[C.LENGTH].fillna(default_length_m) if C.LENGTH in df.columns else default_length_m
    d = d[d[C.LANE_FIXED] >= C.AUX_LANE].sort_values([C.TIME, C.LANE_FIXED, C.POS_LON])
    same = d[C.TIME].eq(d[C.TIME].shift()) & d[C.LANE_FIXED].eq(d[C.LANE_FIXED].shift())
    gap = d[C.POS_LON] - d[C.POS_LON].shift()
    limit = (d["_len"] + d["_len"].shift()) / 2 + margin_m
    hit = same & (gap < limit)
    idx = np.flatnonzero(hit.to_numpy())
    rows = d.index.to_numpy()
    ids = d[C.ID].to_numpy()
    return pd.DataFrame(
        {"row_a": rows[idx - 1], "row_b": rows[idx], "id_a": ids[idx - 1], "id_b": ids[idx],
         "time": d[C.TIME].to_numpy()[idx]}
    )  # fmt: skip


def _damped_episodes(
    conf: pd.DataFrame, dt_s: float, t_min_s: float, resolved: set[tuple[Any, ...]]
) -> list[tuple[tuple[Any, Any], pd.DataFrame]]:  # Any: vehicle IDs and episode times
    """Return the conflict episodes of each pair lasting at least ``t_min_s`` that were not resolved before.

    Episodes are split at gaps of more than 1.5 sampling steps ``dt_s`` [s].

    Returns ``[((id_a, id_b), frame), ...]``; every frame carries ``attrs["episode"] = (start, end)``.
    """
    out = []
    for (va, vb), g in conf.groupby("pair"):  # type: ignore[misc, str-unpack]  # pandas-stubs: key is Scalar
        g = g.sort_values("time")
        t = g["time"].to_numpy().astype("datetime64[ns]").astype(np.int64) / C.NS_PER_S
        breaks = np.flatnonzero(np.diff(t) > 1.5 * dt_s) + 1
        for idx in np.split(np.arange(len(g)), breaks):
            if not len(idx):
                continue
            duration = t[idx[-1]] - t[idx[0]] + dt_s
            start, end = g["time"].iloc[idx[0]], g["time"].iloc[idx[-1]]
            # a conflict that persists after a re-decoding overlaps an episode resolved before: not again
            again = any(k[0] == va and k[1] == vb and k[2] <= end and start <= k[3] for k in resolved)
            if duration < t_min_s - EPS or again:
                continue
            ep = g.iloc[idx].copy()
            ep.attrs["episode"] = (start, end)
            out.append(((va, vb), ep))
    return out


def _hold_window(
    df: TrackFrame,
    veh_index: pd.Index,
    local: npt.NDArray[np.integer[Any]],
    occupied: npt.NDArray[np.integer[Any]],
    t_hold_s: float,
    intervals: EventFrame,
    vid: Hashable,
) -> tuple[npt.NDArray[np.integer[Any]], npt.NDArray[np.integer[Any]]]:
    """Extend the penalty frames of one episode to at least ``t_hold_s`` [s].

    The window grows forward, else backward, on the lane mostly occupied during the episode, without entering the
    vehicle's detector intervals.

    Args:
        df: All samples (``datum``).
        veh_index: Index labels of the vehicle's rows in ``df``.
        local: Positions of the episode's frames within the vehicle.
        occupied: State index (position in the geometry's lanes) occupied at each of these frames.
        t_hold_s: Minimum length of the penalty window [s].
        intervals: Detector intervals of all vehicles.
        vid: The vehicle's ID.

    Returns:
        ``(window, lanes)``: the positions of the penalty window within the vehicle and the state index penalised
        there (``(local, occupied)`` unchanged if the episode is empty).
    """
    if not len(local):
        return local, occupied
    times = df.loc[veh_index, C.TIME].to_numpy().astype("datetime64[ns]").astype(np.int64) / C.NS_PER_S
    i0, i1 = int(local.min()), int(local.max())
    lane = int(np.bincount(occupied).argmax())
    blocked = np.zeros(len(times), dtype=bool)
    if len(intervals):
        iv = intervals[intervals[C.ID] == vid]
        for a, b in zip(pd.to_datetime(iv["time_start"]), pd.to_datetime(iv["time_end"])):
            ta = np.datetime64(a.tz_localize(None) if a.tzinfo else a, "ns").astype(np.int64) / C.NS_PER_S
            tb = np.datetime64(b.tz_localize(None) if b.tzinfo else b, "ns").astype(np.int64) / C.NS_PER_S
            blocked |= (times >= ta) & (times <= tb)
    j = i1
    while j + 1 < len(times) and times[j + 1] - times[i0] <= t_hold_s + EPS and not blocked[j + 1]:
        j += 1
    k = i0
    while times[j] - times[k] < t_hold_s and k - 1 >= 0 and not blocked[k - 1]:
        k -= 1
    window = np.arange(k, j + 1)
    return window, np.full(len(window), lane)


def resolve_conflicts_hmm(
    df: TrackFrame,
    intervals: EventFrame,
    geometry: LaneGeometry,
    params: HmmParams,
    detector: Mapping[str, Any],  # Any: keyword arguments of assign_lanes_hmm
    events: EventFrame,
    margin_m: float = 1.0,
    penalty: float = float(np.log(1e-4)),
    max_iterations: int = 10,
    duplicate_min_overlap_s: float = 1.0,
    duplicate_min_confidence: float = 0.9,
    duplicate_max_lateral_m: float = 0.5,
    damping: tuple[float, float] | None = None,
) -> tuple[TrackFrame, EventFrame, list[dict[str, int]]]:
    """Remove space-time conflicts by penalising and re-decoding the less confident vehicle.

    In every round: find all conflicts (``find_conflicts``); for each pair of
    vehicles, the one with the lower mean ``lane_confidence`` over the
    conflict frames gets ``penalty`` added to its emission for the lane it
    occupies on those frames, and only the penalised vehicles are decoded
    again. Penalties accumulate over rounds. A pair that overlaps for longer
    than ``duplicate_min_overlap_s`` while both are confident (mean
    ``lane_confidence`` > ``duplicate_min_confidence``) and laterally less
    than ``duplicate_max_lateral_m`` apart is probably one vehicle tracked
    twice: it is flagged ``suspected_duplicate_track`` and not re-assigned.
    Rows still in a conflict after ``max_iterations`` rounds get
    ``lane_conflict_unresolved``.

    Args:
        df: Output of ``assign_lanes_hmm`` (sorted by id and datum, index 0..n-1).
        intervals: Detector intervals.
        geometry: Lane geometry.
        params: Model parameters.
        detector: Keyword arguments for ``assign_lanes_hmm`` (``threshold_mps`` and the filter widths).
        events: Event table of ``assign_lanes_hmm``.
        margin_m: Extra longitudinal margin [m] of ``find_conflicts``.
        penalty: Log-probability added per round to the loser's emission for the occupied lane.
        max_iterations: Maximum number of re-decoding rounds.
        duplicate_min_overlap_s: Minimum conflict time [s] (conflict frames x sampling interval) of a suspected
            duplicate.
        duplicate_min_confidence: Minimum mean ``lane_confidence`` of both vehicles of a suspected duplicate.
        duplicate_max_lateral_m: Maximum median lateral distance [m] of a suspected duplicate.
        damping: None (frozen behaviour) or ``(t_min_s, t_hold_s)`` [s]: the frames of a pair are split into
            conflict episodes (gaps of more than 1.5 sampling steps); only episodes of at least ``t_min_s`` are
            resolved; the penalty window of the loser covers the episode extended to at least ``t_hold_s``
            (forward, else backward), without entering the loser's detector intervals; an episode that was
            resolved once is not penalised again.

    Returns:
        ``(df, events, history)``: the updated samples (plus ``suspected_duplicate_track`` and
        ``lane_conflict_unresolved``), the updated events (sorted by ``id`` and ``time_start``) and one dict per
        round (``iteration``, ``conflict_rows``, ``pairs``, ``penalised_vehicles``, ``duplicate_pairs``).
    """
    df = df.copy()
    df[C.SUSPECTED_DUPLICATE_TRACK] = False
    df[C.LANE_CONFLICT_UNRESOLVED] = False
    lanes = geometry.lanes
    lane_pos = {lane: j for j, lane in enumerate(lanes)}
    penalties: dict[Any, FloatArray] = {}  # Any: vehicle IDs
    duplicates: set[tuple[Any, Any]] = set()
    resolved: set[tuple[Any, ...]] = set()  # damping: (id_a, id_b, episode start, episode end) already resolved once
    history = []
    dt_default = float(np.median(np.diff(np.unique(df[C.TIME].to_numpy()).astype("datetime64[ns]").astype(np.int64))))
    dt_default = dt_default / C.NS_PER_S if np.isfinite(dt_default) else C.OUTPUT_STEP_S
    for iteration in range(max_iterations + 1):
        conf = find_conflicts(df, margin_m)
        if len(conf):
            pair = conf[["id_a", "id_b"]].apply(lambda r: tuple(sorted((r.iloc[0], r.iloc[1]), key=str)), axis=1)
            conf = conf.assign(pair=pair)
            conf = conf[~conf["pair"].isin(duplicates)]
        n_rows = int(len(np.unique(np.concatenate([conf["row_a"], conf["row_b"]])))) if len(conf) else 0
        rec = {
            "iteration": iteration,
            "conflict_rows": n_rows,
            "pairs": int(conf["pair"].nunique()) if len(conf) else 0,
        }
        if not len(conf) or iteration == max_iterations:
            rec.update(penalised_vehicles=0, duplicate_pairs=len(duplicates))
            history.append(rec)
            logger.info(f"HMM feasibility round {iteration}: {n_rows} conflict rows, {rec['pairs']} pairs")
            break
        losers = set()
        groups: Any = conf.groupby("pair")  # Any: groupby, or the list of damped episodes below
        if damping is not None:
            groups = _damped_episodes(conf, dt_default, damping[0], resolved)
        for (va, vb), g in groups:
            rows_a = np.where(g["id_a"] == va, g["row_a"], g["row_b"])
            rows_b = np.where(g["id_a"] == va, g["row_b"], g["row_a"])
            conf_a = float(df.loc[rows_a, C.LANE_CONFIDENCE].mean())
            conf_b = float(df.loc[rows_b, C.LANE_CONFIDENCE].mean())
            lateral = float(
                np.median(np.abs(df.loc[rows_a, C.POS_LAT].to_numpy() - df.loc[rows_b, C.POS_LAT].to_numpy()))
            )
            overlap_s = len(g) * dt_default
            if (overlap_s > duplicate_min_overlap_s and min(conf_a, conf_b) > duplicate_min_confidence
                    and lateral < duplicate_max_lateral_m):  # fmt: skip
                duplicates.add((va, vb))
                df.loc[np.concatenate([rows_a, rows_b]), C.SUSPECTED_DUPLICATE_TRACK] = True
                continue
            loser, rows = (va, rows_a) if conf_a <= conf_b else (vb, rows_b)
            losers.add(loser)
            veh_index = df.index[df[C.ID] == loser]
            pen = penalties.setdefault(loser, np.zeros((len(veh_index), len(lanes))))
            local = rows - veh_index[0]
            occupied = df.loc[rows, C.LANE_FIXED].map(lane_pos).to_numpy()
            if damping is not None:
                local, occupied = _hold_window(df, veh_index, local, occupied, damping[1], intervals, loser)
                resolved.add((va, vb, *g.attrs["episode"]))
            pen[local, occupied] += penalty
        rec.update(penalised_vehicles=len(losers), duplicate_pairs=len(duplicates))
        history.append(rec)
        logger.info(
            f"HMM feasibility round {iteration}: {n_rows} conflict rows, {rec['pairs']} pairs, "
            f"{len(losers)} vehicles re-decoded, {len(duplicates)} suspected duplicate pairs"
        )
        if not losers:
            break
        sub = df[df[C.ID].isin(losers)]
        sub_iv = intervals[intervals[C.ID].isin(losers)] if len(intervals) else intervals
        new_sub, new_events = assign_lanes_hmm(
            sub.drop(columns=[C.SUSPECTED_DUPLICATE_TRACK, C.LANE_CONFLICT_UNRESOLVED]), sub_iv, geometry, params,
            penalties={v: penalties[v] for v in losers}, **detector,
        )  # fmt: skip
        cols = [C.LANE_FIXED, C.LANE_CONFIDENCE, C.LANE_POSTERIOR_MARGIN, C.IS_CHANGING_LANE, C.IS_LATERAL_EXCURSION]
        df.loc[sub.index, cols] = new_sub[cols].to_numpy()
        if len(events):
            events = events[~events[C.ID].isin(losers)]
        events = pd.concat([events, new_events], ignore_index=True) if len(new_events) else events
    remaining = find_conflicts(df, margin_m)
    if len(remaining):
        rows = np.concatenate([remaining["row_a"], remaining["row_b"]])
        df.loc[rows, C.LANE_CONFLICT_UNRESOLVED] = ~df.loc[rows, C.SUSPECTED_DUPLICATE_TRACK]
    if len(events):
        events = events.sort_values([C.ID, "time_start"]).reset_index(drop=True)
    return df, events, history


def em_lane_assignment(
    df: TrackFrame,
    intervals: EventFrame,
    geometry: LaneGeometry,
    params: HmmParams,
    detector: Mapping[str, Any],  # Any: keyword arguments of assign_lanes_hmm
    max_iterations: int = 3,
    tolerance: float = 0.001,
    bin_m: float = 10.0,
    smooth_sigma_m: float = 30.0,
    min_points: int = 20,
) -> tuple[TrackFrame, EventFrame, LaneGeometry, list[dict[str, float]]]:
    """Alternate between decoding the lanes and re-estimating the lane geometry (EM-like).

    Iteration 0 decodes with the initial geometry. Each further iteration
    re-estimates ``c_k(s)`` and ``sigma_k`` from the HMM labels of all points
    outside lane changes and excursions (``geometry_from_labels``: median per
    ``bin_m`` bin, Gaussian smoothing ``smooth_sigma_m``, at least
    ``min_points`` per bin) and decodes again. The loop stops when less than
    ``tolerance`` of the labels change or after ``max_iterations``
    re-estimations. Lanes that lose all support keep their previous centre
    and spread.

    Args:
        df: One direction at the native rate after Step 4 (see ``assign_lanes_hmm``).
        intervals: Detector intervals.
        geometry: Initial lane geometry.
        params: Model parameters.
        detector: Keyword arguments for ``assign_lanes_hmm`` (``threshold_mps`` and the filter widths).
        max_iterations: Maximum number of re-estimations.
        tolerance: Share of changed labels below which the loop stops.
        bin_m: Bin length of the re-estimated centres [m].
        smooth_sigma_m: Gaussian smoothing of the re-estimated centres [m].
        min_points: Minimum samples of a lane per bin.

    Returns:
        ``(df, events, geometry, history)``: the output of the last ``assign_lanes_hmm``, the geometry it used and
        one dict per iteration (``iteration``, ``share_changed``, ``mean_confidence``).
    """
    out, events = assign_lanes_hmm(df, intervals, geometry, params, **detector)
    history = [{"iteration": 0, "share_changed": np.nan, "mean_confidence": float(out[C.LANE_CONFIDENCE].mean())}]
    for iteration in range(1, max_iterations + 1):
        exclude = (out[C.IS_CHANGING_LANE] | out[C.IS_LATERAL_EXCURSION]).to_numpy()
        new_geometry = geometry_from_labels(
            out, C.LANE_FIXED, exclude, geometry.zones, bin_m, smooth_sigma_m, min_points, params.sigma_floor_m,
            lanes=geometry.lanes, aux_fallback=params.aux_lane_fallback,
        )  # fmt: skip
        for lane in geometry.lanes:  # keep lanes that lost all support in this iteration
            if lane not in new_geometry.centers:
                new_geometry.centers[lane] = np.interp(new_geometry.s, geometry.s, geometry.center_at(lane, geometry.s))
                new_geometry.sigma[lane] = geometry.sigma.get(lane, params.sigma_floor_m)
        new_geometry.zone_margin_m = geometry.zone_margin_m
        new_geometry.extrapolate = geometry.extrapolate
        new_out, new_events = assign_lanes_hmm(df, intervals, new_geometry, params, **detector)
        share = float((new_out[C.LANE_FIXED].to_numpy() != out[C.LANE_FIXED].to_numpy()).mean())
        history.append(
            {"iteration": iteration, "share_changed": share,
             "mean_confidence": float(new_out[C.LANE_CONFIDENCE].mean())}
        )  # fmt: skip
        logger.info(f"HMM EM iteration {iteration}: {share:.4%} of the labels changed")
        out, events, geometry = new_out, new_events, new_geometry
        if share < tolerance:
            break
    return out, events, geometry, history
