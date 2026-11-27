# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Estimate the lane centres of a direction from the lateral positions and assign a lane to each sample.

A sliding window along ``pos_lon`` fits a Gaussian mixture to the lateral positions (free components selected by
BIC, or the restricted mixture of Chen & Krumm 2010 with equally spaced lanes); the window centres are tracked
across windows by Hungarian matching and every sample gets the nearest tracked centre. The raw track IDs are then
numbered by lateral order (``collapse_and_standardize_lanes``).

Conventions: ``pos_lon`` [m] runs along the travel direction, ``pos_lat`` [m] is positive to the left; lane 0 is the
auxiliary or ramp lane, 1 the rightmost main lane (increasing to the left), -1 not assigned.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

from trajlab import conventions as C
from trajlab.road_layout import lanes_at
from trajlab.typing import FloatArray, TrackFrame

if TYPE_CHECKING:
    from trajlab.road_layout import AuxLaneZone, LaneCountZone

logger = logging.getLogger(__name__)

#: Lane width (m) assumed when only one lane centre is known locally.
FALLBACK_LANE_WIDTH_M = 3.5


def _in_zones(pos_lon: FloatArray, zones: Iterable[AuxLaneZone] | None) -> npt.NDArray[np.bool_]:
    """Return a boolean mask of the positions ``pos_lon`` [m] inside any of the auxiliary-lane zones."""
    mask = np.zeros(len(pos_lon), dtype=bool)
    for zone in zones or []:
        mask |= zone.contains(pos_lon)
    return mask


def _aux_boundary(centers: Iterable[float]) -> float:
    """Return the right boundary [m] of the rightmost main lane: its centre minus half the local lane width."""
    ys = np.sort(np.asarray(list(centers), dtype=float))
    width = float(np.mean(np.diff(ys))) if len(ys) > 1 else FALLBACK_LANE_WIDTH_M
    return float(ys[0] - width / 2.0)


#: Sample size above which the start-value grid search of ``fit_restricted_gmm`` runs on a 1 cm histogram.
GRID_HISTOGRAM_MIN_N = 5000
#: Maximum number of points the k-means clustering of ``collapse_and_standardize_lanes`` runs on (random sample).
KMEANS_MAX_POINTS = 10000
#: Numerical guard: a total weight at most this is treated as zero.
EPS = 1e-9

#: Default priors of the restricted GMM (Chen & Krumm 2010 use nu = 3, varsigma^2 = 4 m^2, eta = 4 m,
#: kappa = 100 for GPS traces with ~4 m noise; varsigma^2 = 0.25 m^2 here (prior mean of sigma^2 =
#: varsigma^2 / (nu - 2) = 0.25 m^2, sigma ~ 0.5 m: lane-keeping spread plus centimetre noise of drone
#: data), and eta = the nominal lane width).
RESTRICTED_GMM_PRIORS = {"eta": 3.75, "kappa": 100.0, "nu": 3.0, "varsigma2": 0.25}


def _normal_logpdf(x: FloatArray, mean: float | FloatArray, var: float | FloatArray) -> FloatArray:
    """Return the log density of a normal distribution with ``mean`` and variance ``var`` at ``x``."""
    return -0.5 * (np.log(2 * np.pi * var) + (x - mean) ** 2 / var)


def _logsumexp(a: FloatArray, axis: int = -1) -> FloatArray:
    """Return ``log(sum(exp(a)))`` along ``axis``, computed with the max shift.

    Same value as ``np.logaddexp.reduce`` up to rounding, an order of magnitude faster (the ufunc reduction runs
    element by element).
    """
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def fit_restricted_gmm(
    y: npt.ArrayLike,
    k: int,
    eta: float = 3.75,
    kappa: float = 100.0,
    nu: float = 3.0,
    varsigma2: float = 0.25,
    aux: bool = False,
    init: dict[str, Any] | None = None,  # Any: floats and the weight array, as returned by this function
    max_iter: int = 200,
    tol: float = 1e-6,
) -> dict[str, Any]:  # Any: floats, arrays and the iteration count
    """Fit the restricted Gaussian mixture of Chen & Krumm (2010) to lateral positions by MAP-EM.

    Main-lane component ``j = 1..k`` has mean ``mu + (j - 1) dmu`` (lanes equally spaced, lane 1 the
    rightmost = lowest ``d``) and the shared variance ``sigma2``. Priors (Chen & Krumm 2010, Sec. 3.3):
    weights and ``mu`` uniform; ``sigma2 ~ Inv-Gamma(nu / 2, varsigma2 / 2)`` (prior mean
    ``varsigma2 / (nu - 2)``); ``dmu | sigma2 ~ N(eta, sigma2 / kappa)``. With ``aux`` an extra
    component (auxiliary lane, right of lane 1) with its own mean and variance (same variance prior)
    is fitted outside the spacing constraint.

    M-step (closed form; ``g_ij`` responsibilities, ``N_j = sum_i g_ij``, ``S_j = sum_i g_ij y_i``,
    ``c_j = j - 1``):

    * ``w_j = N_j / n``;
    * ``(mu, dmu)`` solve ``[[sum N_j, sum c_j N_j], [sum c_j N_j, sum c_j^2 N_j + kappa]] (mu, dmu)^T
      = (sum S_j, sum c_j S_j + kappa eta)^T`` (weighted least squares with the prior on ``dmu``);
    * ``sigma2 = (varsigma2 + kappa (dmu - eta)^2 + SS) / (N_main + nu + 3)`` with
      ``SS = sum_ij g_ij (y_i - mu - c_j dmu)^2``.

    These are the updates of Chen & Krumm (2010), Appendix A (their system ``A (mu, dmu)^T = b`` is
    the one above divided by ``n``). Addition for auxiliary-lane zones (not in the paper): a free
    component with ``a = S_0 / N_0`` and ``tau2 = (varsigma2 + SS_0) / (N_0 + nu + 2)`` (same variance
    prior, flat prior on its mean).

    Args:
        y: Lateral positions [m].
        k: Number of main lanes.
        eta: Prior mean of the lane spacing ``dmu`` [m].
        kappa: Prior strength of the lane spacing (``dmu | sigma2 ~ N(eta, sigma2 / kappa)``).
        nu: Degrees of freedom of the inverse-gamma prior on the variances.
        varsigma2: Scale of the inverse-gamma prior on the variances [m^2].
        aux: If True, add the auxiliary-lane component.
        init: Start values ``{"mu", "dmu", "sigma2", "weights", "aux_mean", "aux_var"}`` (warm start from the
            previous window, e.g. a previous result of this function); None starts from a grid search over ``mu``
            with ``dmu = eta``.
        max_iter: Maximum number of EM iterations.
        tol: Stopping tolerance on the relative change of the log posterior [-].

    Returns:
        A dict with ``mu`` [m] (centre of lane 1), ``dmu`` [m] (lane spacing), ``sigma2`` [m^2], ``weights``
        (main lanes, lane 1 first), ``means`` [m] (main-lane centres, lane 1 first), ``aux_mean`` [m],
        ``aux_var`` [m^2] and ``aux_weight`` (NaN, NaN and 0 without ``aux``), ``n_iter`` and ``log_posterior``.
    """
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    c = np.arange(k, dtype=float)
    if init is None:
        sigma2 = varsigma2
        lo = np.quantile(y, 0.02)
        grid = np.arange(lo - (eta if aux else 0.0), lo + eta, 0.1)

        # all grid candidates at once (blocks bound the memory): components = (aux,) main lanes 1..k. Large
        # samples are scored on a 1 cm histogram (centre error <= 5 mm against sigma ~ 0.5 m; the grid only seeds EM)
        offsets = np.r_[-eta, c * eta] if aux else c * eta
        ys, wts = y, np.ones(n)
        if n > GRID_HISTOGRAM_MIN_N:
            edges = np.arange(y.min(), y.max() + 0.02, 0.01)
            wts, _ = np.histogram(y, bins=edges)
            keep = wts > 0
            ys, wts = (0.5 * (edges[:-1] + edges[1:]))[keep], wts[keep].astype(float)
        block = max(1, int(4_000_000 // max(1, len(ys) * len(offsets))))
        scores = []
        for i in range(0, len(grid), block):
            means = grid[i : i + block, None] + offsets[None, :]
            comp = _normal_logpdf(ys[None, :, None], means[:, None, :], sigma2)
            scores.append(_logsumexp(comp, axis=2) @ wts)
        mu = float(grid[np.argmax(np.concatenate(scores))])
        dmu, weights = eta, np.full(k, 1.0 / k)
        aux_mean, aux_var, aux_w = mu - eta, varsigma2, 0.0
        if aux:
            weights, aux_w = np.full(k, 1.0 / (k + 1)), 1.0 / (k + 1)
    else:
        mu, dmu, sigma2 = init["mu"], init["dmu"], init["sigma2"]
        weights = np.asarray(init.get("weights", np.full(k, 1.0 / k)), dtype=float)
        aux_mean, aux_var = init.get("aux_mean", mu - eta), init.get("aux_var", varsigma2)
        aux_w = 0.1 if aux else 0.0
        if not np.isfinite(aux_mean):
            aux_mean, aux_var = mu - eta, varsigma2
        weights = weights / weights.sum() * (1.0 - aux_w)
    prev = -np.inf
    for it in range(1, max_iter + 1):
        # E-step (log-space for stability)
        floor = 1e-12
        logp = np.log(np.maximum(weights, floor))[None, :] + _normal_logpdf(y[:, None], (mu + c * dmu)[None, :], sigma2)
        if aux:
            logp = np.column_stack([np.log(max(aux_w, floor)) + _normal_logpdf(y, aux_mean, aux_var), logp])
        norm = _logsumexp(logp, axis=1)
        g = np.exp(logp - norm[:, None])
        g0, gm = (g[:, 0], g[:, 1:]) if aux else (np.zeros(n), g)
        # log posterior (up to constants) for the stopping rule
        log_post = norm.sum() - (nu / 2 + 1.5) * np.log(sigma2) - (varsigma2 + kappa * (dmu - eta) ** 2) / (2 * sigma2)
        if aux:
            log_post += -(nu / 2 + 1) * np.log(aux_var) - varsigma2 / (2 * aux_var)
        if abs(log_post - prev) <= tol * max(1.0, abs(log_post)):
            break
        prev = log_post
        # M-step
        nj, sj = gm.sum(axis=0), gm.T @ y
        a = np.array([[nj.sum(), (c * nj).sum()], [(c * nj).sum(), (c**2 * nj).sum() + kappa]])
        b = np.array([sj.sum(), (c * sj).sum() + kappa * eta])
        mu, dmu = np.linalg.solve(a, b)
        resid = y[:, None] - (mu + c * dmu)[None, :]
        ss = float((gm * resid**2).sum())
        sigma2 = (varsigma2 + kappa * (dmu - eta) ** 2 + ss) / (nj.sum() + nu + 3.0)
        weights = nj / n
        if aux:
            n0 = g0.sum()
            aux_w = n0 / n
            if n0 > EPS:
                aux_mean = float((g0 * y).sum() / n0)
                aux_var = float((varsigma2 + (g0 * (y - aux_mean) ** 2).sum()) / (n0 + nu + 2.0))
    return {
        "mu": float(mu),
        "dmu": float(dmu),
        "sigma2": float(sigma2),
        "weights": weights,
        "means": mu + c * dmu,
        "aux_mean": float(aux_mean) if aux else np.nan,
        "aux_var": float(aux_var) if aux else np.nan,
        "aux_weight": float(aux_w) if aux else 0.0,
        "n_iter": it,
        "log_posterior": float(log_post),
    }


#: Consecutive windows a tracked lane may go without a matching window centre before it is removed.
MAX_MISSED_FRAMES = 10
#: Minimum number of lateral positions [-] a window needs for a GMM fit (and below which the car-only sample falls
#: back to all classes, and the auxiliary band is kept in the fit).
MIN_WINDOW_POINTS = 30
#: Minimum spacing [m] of the free-GMM components of one window; fits with closer components are rejected.
MIN_LANE_SEPARATION_M = 2.5
#: Cost of a pair beyond ``max_drift`` in the Hungarian matching (such a pair is never accepted).
UNMATCHED_COST = 1e6


def estimate_lanes_rolling_tracker(
    df_direction: TrackFrame,
    lon_step: float = 50.0,
    window_size: float = 200.0,
    max_lanes: int = 4,
    max_drift: float = 2.0,
    lon_col: str = C.POS_LON,
    lat_col: str = C.POS_LAT,
    aux_lane_zones: Sequence[AuxLaneZone] | None = None,
    gmm_model: Literal["free", "restricted"] = "free",
    gmm_priors: dict[str, float] | None = None,
    lane_count_zones: list[LaneCountZone] | None = None,
) -> tuple[TrackFrame, pd.DataFrame, pd.DataFrame]:
    """Extract and track the lanes of one direction with a rolling GMM and Hungarian matching.

    Processes trajectory data using a sliding longitudinal window. Within each
    window, fits Gaussian Mixture Models (GMM) of varying component counts to
    the lateral positions and selects the best-fitting number of lanes using
    the Bayesian Information Criterion (BIC). A minimum lane separation of
    2.5 m is enforced to prevent spurious components.

    Lane identities are tracked across windows using the Hungarian algorithm
    (linear sum assignment) to minimise the total drift distance between
    consecutive GMM centroids. Lanes that miss more than
    ``MAX_MISSED_FRAMES`` (10) consecutive windows are removed. Each point is
    then assigned to the nearest active lane centroid.

    The returned lane IDs are *raw* tracking IDs (``1, 2, ...`` in order of
    appearance, never ``0``); ``collapse_and_standardize_lanes`` numbers them
    by lateral order afterwards. Points that are never assigned stay ``-1``.

    Auxiliary lanes: inside an ``AuxLaneZone`` every point to the right of
    the rightmost main lane (its local centre minus half the local lane
    width) gets lane ``0`` and is left out of the GMM fit, so that the
    auxiliary lane does not take one of the main-lane components. In windows
    that touch a zone the GMM may use ``max_lanes + 1`` components; if it
    does, the rightmost one is the auxiliary lane and is not tracked as a
    main lane (needed when a zone starts at the beginning of the section and
    no main lane is known yet). Outside zones lane ``0`` never occurs.

    If the DataFrame contains a ``class`` column, GMM fitting is performed
    only on Car-class points; all points are classified against the fitted
    centroids.

    Args:
        df_direction: Samples of one direction in the Frenet frame (``lon_col``, ``lat_col``), optionally with a
            ``class`` column for the car-only fit.
        lon_step: Longitudinal step between window centres [m].
        window_size: Full length of the sliding window [m].
        max_lanes: Maximum number of GMM components (``"free"``: BIC selects up to this number) or the number of
            main lanes (``"restricted"``).
        max_drift: Maximum lateral drift [m] when matching a window centre to a tracked lane; pairs beyond it start
            a new lane.
        lon_col: Column of the longitudinal position [m].
        lat_col: Column of the lateral position [m].
        aux_lane_zones: ``AuxLaneZone`` intervals (``pos_lon`` [m]) in which an auxiliary lane is assigned; None for
            none.
        gmm_model: ``"free"`` (BIC over 1..``max_lanes`` free components) or ``"restricted"``
            (``fit_restricted_gmm`` with exactly ``max_lanes`` equally spaced components, started from the grid
            search and from the previous window, keeping the higher posterior; plus the auxiliary-lane component in
            zones).
        gmm_priors: Priors of the restricted model (``eta``, ``kappa``, ``nu``, ``varsigma2``) overriding
            ``RESTRICTED_GMM_PRIORS``.
        lane_count_zones: ``LaneCountZone`` intervals (lane gain or drop). Each window uses the main-lane count at
            its centre (``max_lanes`` outside the zones): exactly that many components for ``"restricted"``, at
            most that many for ``"free"``. Tracked lanes left without a centre where the count drops are removed at
            once, and lane centres are not back-filled over more than one window (a lane that starts later must not
            appear earlier).

    Returns:
        ``(df_labeled, df_lane_boundaries, df_lane_centers)``:

        - ``df_labeled``: copy of the input with the column ``lane``: raw main-lane tracking IDs (``>= 1``), ``0``
            for the auxiliary lane, ``-1`` for unassigned samples.
        - ``df_lane_boundaries``: columns ``km`` (window centre, ``pos_lon`` [m]) and ``boundary`` (lateral
            position of a lane boundary [m]).
        - ``df_lane_centers``: columns ``km_bin`` (window centre [m]), ``lane`` (raw ID) and ``center_y`` (tracked
            lane centre [m]). Its ``attrs["windows"]`` holds one row per window: ``km_bin``, ``n_fit`` (main-lane
            centres of the window fit), ``n_tracked`` (tracked lanes before the window), ``n_matched`` and
            ``lane_lost`` (a tracked lane got no centre of the window fit). The ``attrs`` entry is missing when no
            lane centre was found.

    Raises:
        ValueError: If ``gmm_model`` is neither ``"free"`` nor ``"restricted"`` (checked after the early return for
            fewer than 10 samples).
    """
    df = df_direction.copy()
    df[C.LANE] = C.UNASSIGNED_LANE
    in_zone_all = _in_zones(df[lon_col].to_numpy(), aux_lane_zones)

    valid_lon = df[lon_col].dropna()
    if valid_lon.empty or len(df) < 10:
        return df, *_empty_lane_tables()
    km_bins = np.arange((valid_lon.min() // lon_step) * lon_step, valid_lon.max() + lon_step, lon_step)
    priors: dict[str, Any] = {**RESTRICTED_GMM_PRIORS, **(gmm_priors or {})}  # Any: keyword arguments
    if gmm_model not in ("free", "restricted"):
        raise ValueError(f"gmm_model must be 'free' or 'restricted', got {gmm_model!r}")

    tracks = _LaneTracks()
    warm = None  # restricted fit of the previous window (warm start)
    lane_centers_history: list[dict[str, Any]] = []  # Any: km_bin, lane and centre per record
    window_rows = []
    for km_center in km_bins:
        # 1. the window sample (main lanes only)
        mask_window = (df[lon_col] >= km_center - window_size / 2) & (df[lon_col] < km_center + window_size / 2)
        if aux_lane_zones:
            mask_window = _without_aux_band(mask_window, df[lat_col].to_numpy(), in_zone_all, tracks.centres())
        y_vals_window = _fit_sample(df, mask_window, lat_col)
        # 2. the lane centres of the window fit
        in_zone_window = bool(aux_lane_zones) and bool(in_zone_all[mask_window.to_numpy()].any())
        k_here: int = lanes_at(km_center, max_lanes, lane_count_zones) if lane_count_zones else max_lanes  # type: ignore[assignment]  # lanes_at returns int for a scalar position
        local_means, warm = _window_centres(y_vals_window, k_here, in_zone_window, gmm_model, priors, warm)
        # 3. track them: match, start new lanes, age and remove the unmatched ones
        n_tracked_before = len(tracks.lanes)
        matched_global, avg_shift = tracks.match(local_means, max_drift)
        window_rows.append({"km_bin": km_center, "n_fit": len(local_means), "n_tracked": n_tracked_before,
                            "n_matched": len(matched_global),
                            "lane_lost": n_tracked_before > 0 and len(matched_global) < min(n_tracked_before, k_here)})  # fmt: skip  # noqa: E501
        lane_drop = bool(lane_count_zones) and len(tracks.lanes) > k_here and len(local_means) > 0
        tracks.age_unmatched(matched_global, avg_shift)
        if lane_drop:  # tracked lanes without a centre of this window end here
            tracks.end_unmatched(matched_global)
        lane_centers_history += [{"km_bin": km_center, C.LANE: g_id, "center_y": data["y"]}
                                 for g_id, data in tracks.lanes.items()]  # fmt: skip

    if not lane_centers_history:
        return df, *_empty_lane_tables()
    pivot_centers = pd.DataFrame(lane_centers_history).pivot(index="km_bin", columns=C.LANE, values="center_y")
    pivot_centers = pivot_centers.bfill(limit=1 if lane_count_zones else MAX_MISSED_FRAMES)

    # 4. every sample gets the nearest lane centre of its bin
    _label_samples(df, pivot_centers, lon_step, lon_col, lat_col, in_zone_all if aux_lane_zones else None)
    df_centers = pd.DataFrame(
        pivot_centers.reset_index()
        .melt(id_vars="km_bin", var_name=C.LANE, value_name="center_y")
        .dropna()
        .to_dict("records")
    )
    df_centers.attrs["windows"] = pd.DataFrame(window_rows)
    return df, _lane_boundaries(pivot_centers), df_centers


def _empty_lane_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the empty boundary and centre tables of ``estimate_lanes_rolling_tracker``."""
    return pd.DataFrame(columns=["km", "boundary"]), pd.DataFrame(columns=["km_bin", C.LANE, "center_y"])


def _without_aux_band(
    mask_window: pd.Series, pos_lat: FloatArray, in_zone_all: npt.NDArray[np.bool_], centres: list[float]
) -> pd.Series:
    """Leave the auxiliary band out of the main-lane fit of a window.

    Args:
        mask_window: Samples of the window.
        pos_lat: Lateral position of every sample [m].
        in_zone_all: Samples inside an auxiliary-lane zone.
        centres: Centres of the tracked lanes [m]; before any lane is known, all samples inside zones are left out.

    Returns:
        The window mask without the samples inside zones right of the rightmost main lane; unchanged if fewer than
        ``MIN_WINDOW_POINTS`` samples would be left.
    """
    if centres:
        aux_band = in_zone_all & (pos_lat < _aux_boundary(centres))
    else:
        aux_band = in_zone_all
    if (mask_window & ~aux_band).sum() >= MIN_WINDOW_POINTS:
        mask_window = mask_window & ~aux_band
    return mask_window


def _fit_sample(df: TrackFrame, mask_window: pd.Series, lat_col: str) -> FloatArray:
    """Return the lateral positions [m] of a window to fit, as a column: cars only if a ``class`` column exists.

    Args:
        df: Samples of the direction.
        mask_window: Samples of the window.
        lat_col: Column of the lateral position [m].

    Returns:
        The positions of the cars in the window, or of all samples in the window when there is no ``class`` column
        or fewer than ``MIN_WINDOW_POINTS`` cars.
    """
    if C.CLASS in df.columns:
        mask_window_gmm = mask_window & (df[C.CLASS].astype(str).str.lower() == "car")
        y_vals_window: FloatArray = df.loc[mask_window_gmm, lat_col].values.reshape(-1, 1)  # type: ignore[union-attr]  # pandas-stubs: .values may be an ExtensionArray
        if len(y_vals_window) < MIN_WINDOW_POINTS:
            y_vals_window = df.loc[mask_window, lat_col].values.reshape(-1, 1)
        return y_vals_window
    return df.loc[mask_window, lat_col].values.reshape(-1, 1)


def _window_centres(
    y_vals_window: FloatArray,
    k_here: int,
    in_zone_window: bool,
    gmm_model: Literal["free", "restricted"],
    priors: dict[str, Any],  # Any: keyword arguments of fit_restricted_gmm
    warm: dict[str, Any] | None,  # Any: a result of fit_restricted_gmm
) -> tuple[Any, dict[str, Any] | None]:  # Any: sorted centres (array) or an empty list
    """Fit the window and return its main-lane centres, sorted from right to left.

    A window touching an auxiliary-lane zone may contain the auxiliary lane as an extra band (always, while no main
    lane is known yet to separate it): the restricted model then adds its auxiliary component, the free model may use
    one more component, and the rightmost one is dropped if all of them are used.

    Args:
        y_vals_window: Lateral positions of the window [m], as a column.
        k_here: Number of main lanes at the window centre.
        in_zone_window: The window touches an auxiliary-lane zone.
        gmm_model: ``"free"`` or ``"restricted"``.
        priors: Priors of the restricted model.
        warm: Restricted fit of the previous window (warm start), or None.

    Returns:
        ``(centres, warm)``: the centres [m] (an empty list if the window has fewer than ``MIN_WINDOW_POINTS``
        positions or no admissible free fit) and the warm start for the next window (this window's restricted fit).
    """
    if len(y_vals_window) < MIN_WINDOW_POINTS:
        return [], warm
    if gmm_model == "restricted":
        # EM finds local optima: start from the previous window (keeps the order stable) and from
        # the grid search, keep the higher posterior. A warm start alone can lock into a wrong
        # spacing after a short lateral jump (one camera hand-over of campaign 1b: spacing 2.1 m instead of 3.75 m).
        y_win = y_vals_window.ravel()
        fit = fit_restricted_gmm(y_win, k_here, aux=in_zone_window, init=None, **priors)
        if warm is not None and len(warm["weights"]) == k_here:
            fit_warm = fit_restricted_gmm(y_win, k_here, aux=in_zone_window, init=warm, **priors)
            if fit_warm["log_posterior"] >= fit["log_posterior"]:
                fit = fit_warm
        return np.sort(fit["means"]), fit
    local_means = _free_gmm_centres(y_vals_window, k_here + 1 if in_zone_window else k_here)
    if in_zone_window and len(local_means) == k_here + 1:
        local_means = local_means[1:]  # the rightmost band is the auxiliary lane
    return local_means, warm


def _free_gmm_centres(y_vals_window: FloatArray, k_max: int) -> Any:  # Any: sorted array or an empty list
    """Return the sorted means [m] of the free GMM with the lowest BIC over 1..``k_max`` components.

    Fits with two components closer than ``MIN_LANE_SEPARATION_M`` and component counts that fail are skipped.

    Args:
        y_vals_window: Lateral positions of the window [m], as a column.
        k_max: Maximum number of components.

    Returns:
        The means of the best fit, or an empty list if no fit is admissible.
    """
    best_gmm = None
    best_bic = np.inf
    for k in range(1, k_max + 1):
        try:
            gmm = GaussianMixture(n_components=k, random_state=42)
            # Small or degenerate windows often do not converge;
            # silence only that, and only here.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gmm.fit(y_vals_window)

            means = np.sort(gmm.means_.flatten())
            if k > 1 and np.min(np.diff(means)) < MIN_LANE_SEPARATION_M:
                continue

            bic = gmm.bic(y_vals_window)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
        except ValueError:
            # GaussianMixture.fit rejects NaN / infinite lateral positions and ill-defined covariances
            # (numpy's LinAlgError is a ValueError); such a component count is skipped.
            continue
    if best_gmm is None:
        return []
    return np.sort(best_gmm.means_.flatten())


@dataclass
class _LaneTracks:
    """The lanes tracked across the windows: raw ID -> ``{"y": centre [m], "missed": windows without a match}``.

    Attributes:
        lanes: Tracked lanes, in order of appearance.
        next_id: Raw ID of the next new lane; IDs start at the first main-lane ID so that 0 stays free for the
            auxiliary lane.
    """

    lanes: dict[int, dict[str, Any]] = field(default_factory=dict)  # Any: centre (float) and missed count (int)
    next_id: int = C.FIRST_MAIN_LANE

    def centres(self) -> list[float]:
        """Return the centres of the tracked lanes.

        Returns:
            The centres [m], in order of appearance of the lanes.
        """
        return [v["y"] for v in self.lanes.values()]

    def _start(self, y: float) -> None:
        """Start a new tracked lane at the centre ``y`` [m]."""
        self.lanes[self.next_id] = {"y": y, "missed": 0}
        self.next_id += 1

    def match(self, local_means: Any, max_drift: float) -> tuple[set[int], float]:  # Any: array or empty list
        """Match the window centres to the tracked lanes (Hungarian) and start a lane for each unmatched centre.

        A matched lane moves to ``0.7 * old + 0.3 * window centre``. Without tracked lanes every centre starts one.

        Args:
            local_means: Main-lane centres of the window fit [m].
            max_drift: Maximum lateral distance [m] of a matched pair.

        Returns:
            ``(matched IDs, mean shift [m])``: the tracked lanes that got a window centre and the mean lateral shift
            (window centre minus tracked centre) of the matched pairs (0 without a match).
        """
        matched_local = set()
        matched_global = set()
        y_shift_sum = 0.0
        y_shift_count = 0

        if len(local_means) > 0:
            if not self.lanes:
                for m in local_means:
                    self._start(m)
            else:
                active_ids = list(self.lanes.keys())
                active_ys = [self.lanes[i]["y"] for i in active_ids]
                cost_matrix = _drift_costs(local_means, active_ys, max_drift)
                row_ind, col_ind = linear_sum_assignment(cost_matrix)

                for r, c in zip(row_ind, col_ind):
                    if cost_matrix[r, c] < max_drift:
                        g_id = active_ids[c]
                        y_shift = local_means[r] - self.lanes[g_id]["y"]
                        y_shift_sum += y_shift
                        y_shift_count += 1

                        self.lanes[g_id]["y"] = 0.7 * self.lanes[g_id]["y"] + 0.3 * local_means[r]
                        self.lanes[g_id]["missed"] = 0
                        matched_local.add(r)
                        matched_global.add(g_id)

                for i, m in enumerate(local_means):
                    if i not in matched_local:
                        self._start(m)

        avg_shift = y_shift_sum / y_shift_count if y_shift_count > 0 else 0.0
        return matched_global, avg_shift

    def age_unmatched(self, matched_global: set[int], avg_shift: float) -> None:
        """Move the unmatched lanes by the mean shift, count the miss, and remove those missed too often.

        Args:
            matched_global: Tracked lanes that got a window centre.
            avg_shift: Mean lateral shift of the matched pairs [m].
        """
        lanes_to_delete = []
        for g_id in list(self.lanes.keys()):
            if g_id not in matched_global:
                self.lanes[g_id]["y"] += avg_shift
                self.lanes[g_id]["missed"] += 1
                if self.lanes[g_id]["missed"] > MAX_MISSED_FRAMES:
                    lanes_to_delete.append(g_id)
        for g_id in lanes_to_delete:
            del self.lanes[g_id]

    def end_unmatched(self, matched_global: set[int]) -> None:
        """Remove every tracked lane without a window centre (lane drop).

        Args:
            matched_global: Tracked lanes that got a window centre.
        """
        for g_id in [g for g in self.lanes if g not in matched_global]:
            del self.lanes[g_id]


def _drift_costs(local_means: Any, active_ys: list[float], max_drift: float) -> FloatArray:  # Any: array or list
    """Return the matching costs: ``|window centre - tracked centre|`` [m], ``UNMATCHED_COST`` beyond ``max_drift``.

    Args:
        local_means: Window centres [m] (rows).
        active_ys: Tracked centres [m] (columns).
        max_drift: Maximum lateral distance [m] of a matched pair.

    Returns:
        The cost matrix, window centres x tracked lanes.
    """
    cost_matrix = np.zeros((len(local_means), len(active_ys)))
    for i, m in enumerate(local_means):
        for j, y in enumerate(active_ys):
            dist = abs(m - y)
            cost_matrix[i, j] = dist if dist < max_drift else UNMATCHED_COST
    return cost_matrix


def _label_samples(
    df: TrackFrame,
    pivot_centers: pd.DataFrame,
    lon_step: float,
    lon_col: str,
    lat_col: str,
    aux_in_zone: npt.NDArray[np.bool_] | None,
) -> None:
    """Give every sample of a bin the raw ID of the nearest lane centre of the bin (lane 0 in the auxiliary band).

    Args:
        df: Samples; the column ``lane`` is set in place.
        pivot_centers: Lane centres [m], window centres (``km_bin``) x raw lane IDs, NaN where a lane is absent.
        lon_step: Length of a bin [m] around its window centre.
        lon_col: Column of the longitudinal position [m].
        lat_col: Column of the lateral position [m].
        aux_in_zone: Samples inside an auxiliary-lane zone; None without zones. Those right of the rightmost main
            lane get lane 0.
    """
    for km_center, row in pivot_centers.iterrows():
        active_lanes_bin = row.dropna()
        if active_lanes_bin.empty:
            continue
        mask_bin = (df[lon_col] >= km_center - lon_step / 2) & (df[lon_col] < km_center + lon_step / 2)  # type: ignore[operator]  # pandas-stubs: iterrows label is Hashable
        idx_bin = df.index[mask_bin]
        if len(idx_bin) == 0:
            continue

        a_ids = active_lanes_bin.index.values
        a_ys: FloatArray = active_lanes_bin.values  # type: ignore[assignment]  # pandas-stubs: .values may be an ExtensionArray
        pts_y = df.loc[idx_bin, lat_col].values
        dists = np.abs(pts_y[:, None] - a_ys[None, :])
        best_lane_indices = np.argmin(dists, axis=1)

        mapped_labels = np.asarray([a_ids[idx] for idx in best_lane_indices])
        if aux_in_zone is not None:
            aux_points = aux_in_zone[np.flatnonzero(mask_bin.to_numpy())] & (pts_y < _aux_boundary(a_ys))
            mapped_labels[aux_points] = C.AUX_LANE
        df.loc[idx_bin, C.LANE] = mapped_labels


def _lane_boundaries(pivot_centers: pd.DataFrame) -> pd.DataFrame:
    """Return the lane boundaries per window centre: midpoints between the centres, half a lane width outside.

    Args:
        pivot_centers: Lane centres [m], window centres (``km_bin``) x raw lane IDs, NaN where a lane is absent.

    Returns:
        Columns ``km`` (window centre [m]) and ``boundary`` (lateral position [m]), from right to left per window; the
        outer boundaries use the mean lane width of the window (``FALLBACK_LANE_WIDTH_M`` with a single lane).
    """
    lane_boundaries = []
    for km_center, row in pivot_centers.iterrows():
        active_lanes_bin = row.dropna()
        if active_lanes_bin.empty:
            continue
        sorted_ys: FloatArray = np.sort(active_lanes_bin.values)  # type: ignore[arg-type]  # pandas-stubs: .values may be an ExtensionArray
        lane_width: float
        if len(sorted_ys) > 1:
            lane_width = np.mean(np.diff(sorted_ys))
        else:
            lane_width = FALLBACK_LANE_WIDTH_M

        lane_boundaries.append({"km": km_center, "boundary": sorted_ys[0] - (lane_width / 2.0)})
        for i in range(len(sorted_ys) - 1):
            bound = (sorted_ys[i] + sorted_ys[i + 1]) / 2.0
            lane_boundaries.append({"km": km_center, "boundary": bound})
        lane_boundaries.append({"km": km_center, "boundary": sorted_ys[-1] + (lane_width / 2.0)})
    return pd.DataFrame(lane_boundaries)


def collapse_and_standardize_lanes(
    df: TrackFrame,
    max_lanes: int,
    lat_col: str = C.POS_LAT,
    random_state: int = 42,
) -> TrackFrame:
    """Number the main lanes by lateral order and collapse surplus tracks.

    After the rolling-window GMM tracker runs, raw main-lane IDs are in
    order of appearance and may be fragmented (e.g. 1, 4, 7) or more than
    the road has lanes. This function always renumbers them strictly by
    lateral position: the lowest ``pos_lat`` band (rightmost lane) becomes
    ``1``, the next one to the left ``2``, and so on.

    * If there are at most ``max_lanes`` raw main lanes, they are ranked by
      their median lateral position.
    * Otherwise 1D KMeans with ``max_lanes`` clusters is fitted on the
      lateral positions of the main-lane points (on a reproducible random
      sample of at most 10 000 points), and each raw lane is mapped to its
      nearest cluster centre, numbered from right to left.

    The auxiliary lane (``0``) and unassigned points (``-1``) are kept as
    they are and never mapped to a main-lane ID.

    Args:
        df: Samples with a ``lane`` column (raw lane IDs) and the lateral position column.
        max_lanes: Number of main lanes (``PipelineConfig.n_main_lanes``).
        lat_col: Column of the lateral position [m] used to order the lanes.
        random_state: Seed of the KMeans sample and initialisation.

    Returns:
        A copy of ``df`` with the main lanes renumbered to ``1..max_lanes`` (or fewer if fewer lanes are observed);
        unchanged copy if ``df`` is empty, has no ``lane`` column or no main-lane sample.
    """
    df = df.copy()
    if df.empty or C.LANE not in df.columns:
        return df

    is_main = df[C.LANE] >= C.FIRST_MAIN_LANE
    raw_lanes = np.sort(df.loc[is_main, C.LANE].unique())
    if len(raw_lanes) == 0:
        return df

    raw_medians = df.loc[is_main].groupby(C.LANE)[lat_col].median()
    if len(raw_lanes) <= max_lanes:
        order = raw_medians.sort_values().index
        lane_mapping = {raw: C.FIRST_MAIN_LANE + rank for rank, raw in enumerate(order)}
    else:
        sample_pts = df.loc[is_main, lat_col].to_numpy()
        if len(sample_pts) > KMEANS_MAX_POINTS:
            rng = np.random.default_rng(random_state)
            sample_pts = rng.choice(sample_pts, KMEANS_MAX_POINTS, replace=False)
        kmeans = KMeans(n_clusters=max_lanes, random_state=random_state, n_init=10)
        kmeans.fit(sample_pts.reshape(-1, 1))
        standard_centers = np.sort(kmeans.cluster_centers_.flatten())
        lane_mapping = {
            raw: C.FIRST_MAIN_LANE + int(np.argmin(np.abs(standard_centers - center_y)))
            for raw, center_y in raw_medians.items()
        }
        logger.info(f"Mapped and collapsed {len(raw_lanes)} raw lanes to {max_lanes} standardized lanes.")

    df.loc[is_main, C.LANE] = df.loc[is_main, C.LANE].map(lane_mapping).astype(df[C.LANE].dtype)
    return df


extract_lanes_rolling_tracker = estimate_lanes_rolling_tracker  # alias for code that predates the rename; not public
