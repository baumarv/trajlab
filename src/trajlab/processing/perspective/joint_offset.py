# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Estimate the lane geometry and the HGV lateral offset jointly (``perspective.correction = "joint_gmm"``).

**Experimental.** Not part of the supported API: kept for reproducibility of documented
experiments; interfaces may change or be removed without notice.

Instead of the nested diagnostic pipeline passes of ``class_offset_empirical``, the HGV offset is a
parameter of the restricted lane mixture of Chen & Krumm (2010) (``fit_restricted_gmm_joint``): in
every rolling window cars and HGVs share the lane centres ``mu_j = mu + (j - 1) dmu``; HGVs are
displaced by ``delta``. Lateral positions ``d`` [m] are positive to the left; lane 1 (index 0 in the
arrays) is the rightmost main lane.

Positions are first referred to a road-edge profile computed from **cars only** (their positions are
not displaced by perspective), so the profile is not pulled by displaced HGVs; the estimated offset is
then subtracted from the projected HGV positions and the regular alignment follows.

Scopes (``perspective.joint_offset_scope``):

* ``"global"``: one ``delta`` per recording and direction. The profile log posterior ``L(delta)``
  (all other parameters maximised per window, windows weighted by ``step / window`` for their overlap)
  is evaluated on a grid; its maximum starts an alternating refinement (window fits with fixed
  ``delta`` -> closed-form global update from the pooled sufficient statistics).
* ``"lane"``: one ``delta_k`` per lane with a hierarchical prior ``delta_k ~ N(delta_bar,
  lane_tau^2)``, ``delta_bar ~ N(0, tau^2)`` (a lane without cars falls back to ``delta_bar``).
* ``"piecewise"``: one ``delta_m`` per longitudinal section with ``delta_m ~ N(0, tau^2)`` and a
  smoothness prior ``delta_m - delta_{m-1} ~ N(0, smooth_tau^2)``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from trajlab import conventions as C
from trajlab.processing.lanes.geometry import _normal_logpdf, fit_restricted_gmm
from trajlab.processing.alignment.road_edge import align_to_lower_bound
from trajlab.road_layout import AuxLaneZone, LaneCountZone, lanes_at
from trajlab.typing import FloatArray, TrackFrame

if TYPE_CHECKING:
    from trajlab.processing.alignment import AlignmentParams
    from trajlab.processing.perspective.hgv_offsets import PerspectiveParams


class LaneSettings(Protocol):
    """The lane settings ``estimate_joint_offset`` reads (the configuration section ``lanes`` has them as well)."""

    @property
    def n_main_lanes(self) -> int:
        """Number of main lanes outside the lane-count zones."""

    @property
    def auxiliary_lane_zones(self) -> Sequence[AuxLaneZone]:
        """Auxiliary-lane zones."""

    @property
    def lane_count_zones(self) -> Sequence[LaneCountZone]:
        """Lane-count zones."""

    @property
    def lon_step_m(self) -> float:
        """Step of the rolling window [m]."""

    @property
    def window_size_m(self) -> float:
        """Length of the rolling window [m]."""

    @property
    def gmm_prior_eta_m(self) -> float:
        """Prior lane width [m]."""

    @property
    def gmm_prior_kappa(self) -> float:
        """Prior strength of the lane width."""

    @property
    def gmm_prior_nu(self) -> float:
        """Prior degrees of freedom of the lane variance."""

    @property
    def gmm_prior_varsigma2_m2(self) -> float:
        """Prior lane variance [m^2]."""

    def max_main_lanes(self) -> int:
        """Return the largest number of main lanes anywhere on the section.

        Returns:
            The largest number of main lanes.
        """


logger = logging.getLogger(__name__)

#: Class labels (exact, case-sensitive) treated as HGVs by the joint estimate.
HGV_CLASSES = ("Heavy Vehicle", "Bus", "Trailer")
#: Class labels (exact, case-sensitive) treated as cars by the joint estimate.
CAR_CLASSES = ("Car",)
#: Numerical guard against a zero divisor.
EPS = 1e-12
#: Guard [m] that makes the end of the profile grid inclusive.
EPS_RANGE_M = 1e-9
#: Floor of probabilities and weights before their logarithm.
LOG_FLOOR = 1e-300
#: Convergence tolerance of the per-window fits of the rolling estimate.
WINDOW_FIT_TOL = 1e-6

if TYPE_CHECKING:
    #: One rolling window: ``centre`` [m], ``y_car`` / ``y_hgv`` (lateral positions [m]), ``k`` (lanes), ``v0``
    #: (start HGV lane weights) and cached fits; Any because the values are floats, arrays and dicts.
    Window = dict[str, Any]


def right_lane_alpha(k: int, strength: float = 0.5) -> FloatArray:
    """Return a weak Dirichlet prior on the HGV lane weights favouring the right lanes: 1 + strength ... 1.

    Args:
        k: Number of lanes.
        strength: Extra weight of the rightmost lane, decreasing linearly to 0 for the leftmost lane.

    Returns:
        Dirichlet parameters, rightmost lane first.
    """
    return 1.0 + strength * np.linspace(1.0, 0.0, k)


def hgv_lane_start_weights(k: int, exclude_left: bool = True) -> FloatArray:
    """Return the start values of the HGV lane weights.

    Uniform, or 0 for the leftmost lane when ``exclude_left`` and ``k >= 3`` (HGVs above 3.5 t may not use the left
    lane of three or more, StVO section 7(3c)). With the Dirichlet weight ``alpha = 1`` of that lane the EM keeps it
    at 0.

    Args:
        k: Number of lanes.
        exclude_left: Start the leftmost lane at weight 0 (only for ``k >= 3``).

    Returns:
        Weights summing to 1, rightmost lane first.
    """
    v = np.ones(k)
    if exclude_left and k >= 3:
        v[-1] = 0.0
    return v / v.sum()


def _windows(s: FloatArray, d: FloatArray, is_hgv: npt.NDArray[np.bool_], is_car: npt.NDArray[np.bool_],
             step: float, size: float, n_lanes: int, lane_count_zones: Sequence[LaneCountZone] | None,
             exclude: npt.NDArray[np.bool_]) -> list[Window]:  # fmt: skip
    """Return the rolling windows (centres every ``step`` [m], length ``size`` [m]) with at least 30 cars.

    Rows in ``exclude`` are left out; the lane count per window comes from the ``LaneCountZone`` list (else
    ``n_lanes``).
    """
    out = []
    lo, hi = np.nanmin(s), np.nanmax(s)
    for centre in np.arange((lo // step) * step, hi + step, step):
        m = (s >= centre - size / 2) & (s < centre + size / 2) & ~exclude
        yc, yh = d[m & is_car], d[m & is_hgv]
        if len(yc) < 30:
            continue
        k = int(lanes_at(centre, n_lanes, lane_count_zones)) if lane_count_zones else n_lanes
        out.append({"centre": float(centre), "y_car": yc, "y_hgv": yh, "k": k})
    return out


def _fit_window(
    w: Window,
    delta: float | FloatArray,
    priors: Mapping[str, Any],  # Any: keyword arguments of the mixture fits
    alpha_strength: float,
    init: dict[str, Any] | None = None,
    tol: float = 1e-7,
) -> dict[str, Any]:  # Any: the result dict of fit_restricted_gmm_joint
    """Fit one window with a fixed offset (scalar or per lane) by ``fit_restricted_gmm_joint``.

    Without a matching ``init`` the geometry starts from a car-only restricted fit (cached in the window).
    """
    k = w["k"]
    alpha = right_lane_alpha(k, alpha_strength) if alpha_strength else None
    if init is not None and len(init["w"]) == k:
        return fit_restricted_gmm_joint(
            w["y_car"], w["y_hgv"], k, delta=delta, alpha=alpha, init=init, tol=tol, **priors
        )
    if "_base" not in w:  # car-only start geometry, cached per window
        w["_base"] = fit_restricted_gmm(w["y_car"], k, **priors)
    base = w["_base"]
    seed = {"mu": base["mu"], "dmu": base["dmu"], "sigma2": base["sigma2"], "sigma2_h": base["sigma2"],
            "w": np.asarray(base["weights"]), "v": w["v0"], "delta": 0.0}  # fmt: skip
    return fit_restricted_gmm_joint(w["y_car"], w["y_hgv"], k, delta=delta, alpha=alpha, init=seed, tol=tol, **priors)


def _subsample(windows: Sequence[Window], max_points: int, seed: int = 0) -> list[Window]:
    """Return the windows thinned to at most ``max_points`` points of the larger class.

    Cars and HGVs are thinned by the same fraction (keeps their relative weight); ``factor`` restores the full
    log-likelihood.
    """
    rng = np.random.default_rng(seed)
    out = []
    for w in windows:
        yc, yh = w["y_car"], w["y_hgv"]
        frac = min(1.0, max_points / max(len(yc), len(yh), 1))
        if frac < 1.0:
            yc = rng.choice(yc, size=max(1, round(frac * len(yc))), replace=False)
            yh = rng.choice(yh, size=round(frac * len(yh)), replace=False) if len(yh) else yh
        out.append({k: v for k, v in w.items() if k != "_base"} | {"y_car": yc, "y_hgv": yh, "factor": 1.0 / frac})
    return out


def profile_log_posterior(windows: Sequence[Window], grid: FloatArray, priors: Mapping[str, Any], tau: float,
                          alpha_strength: float, weight: float, max_points: int = 2000) -> FloatArray:  # fmt: skip
    """Return the profile log posterior ``L(delta)`` on ``grid``.

    ``L(delta)`` is the sum of the window log posteriors at fixed ``delta`` plus the prior of ``delta``. Each grid
    point is fitted warm-started along the grid from both ends and fresh from the car-only geometry; the highest
    value is kept (warm starts alone can stay in a poor geometry over long stretches of the grid). For speed each
    window is thinned to ``max_points`` points of the larger class (same fraction for both classes) and its log
    posterior scaled back (diagnostic use; the estimate itself uses all points).

    Args:
        windows: Rolling windows (``_windows``, with ``v0``).
        grid: Offsets ``delta`` [m].
        priors: Priors of the restricted mixture (``eta``, ``kappa``, ``nu``, ``varsigma2``).
        tau: Standard deviation of the prior of ``delta`` [m].
        alpha_strength: Strength of the right-lane Dirichlet prior (``right_lane_alpha``); 0 for none.
        weight: Weight of a window (``step / window size``, for the overlap).
        max_points: Maximum points of the larger class per window.

    Returns:
        ``L(delta)`` per grid value (up to a constant).
    """
    sub = _subsample(windows, max_points)
    values = np.full(len(grid), -np.inf)
    for order, warm in ((np.arange(len(grid)), True), (np.arange(len(grid))[::-1], True),
                        (np.arange(len(grid)), False)):  # fmt: skip
        inits: list[dict[str, Any] | None] = [None] * len(sub)
        for i in order:
            total = 0.0
            for j, w in enumerate(sub):
                f = _fit_window(w, float(grid[i]), priors, alpha_strength, init=inits[j], tol=WINDOW_FIT_TOL)
                inits[j] = f if warm else None
                total += w["factor"] * f["log_posterior"]
            values[i] = max(values[i], weight * total - grid[i] ** 2 / (2 * tau**2))
    return values


def profile_diagnosis(grid: FloatArray, values: npt.ArrayLike, threshold: float = 10.0) -> dict[str, Any]:
    """Find the local maxima of ``L(delta)`` and flag a second mode within ``threshold``.

    Args:
        grid: Offsets ``delta`` [m].
        values: ``L(delta)`` per grid value (``profile_log_posterior``).
        threshold: Log-posterior difference [-] (nats); a second local maximum less than this below the best
            makes the profile multimodal.

    Returns:
        A dict with ``delta_at_max`` [m], ``n_local_maxima``, ``local_maxima`` [m] (best first; maxima within 2
        grid steps of a better one are merged), ``second_mode`` [m] (or None), ``gap`` (log posterior difference
        to the second mode; inf without one) and ``multimodal``.
    """
    v = np.asarray(values, dtype=float)
    peaks = [i for i in range(len(v)) if (i == 0 or v[i] >= v[i - 1]) and (i == len(v) - 1 or v[i] >= v[i + 1])]
    peaks = sorted(peaks, key=lambda i: -v[i])
    # merge plateau neighbours
    kept: list[int] = []
    for i in peaks:
        if all(abs(i - j) > 2 for j in kept):
            kept.append(i)
    best = kept[0]
    second = kept[1] if len(kept) > 1 else None
    gap = float(v[best] - v[second]) if second is not None else float("inf")
    return {"delta_at_max": float(grid[best]), "n_local_maxima": len(kept),
            "local_maxima": [float(grid[i]) for i in kept],
            "second_mode": float(grid[second]) if second is not None else None, "gap": gap,
            "multimodal": bool(gap < threshold)}  # fmt: skip


def estimate_joint_offset(
    df: TrackFrame, cfg: PerspectiveParams, lanes_cfg: LaneSettings, align_cfg: AlignmentParams
) -> dict[str, Any]:  # Any: estimates, arrays and diagnostics
    """Estimate the HGV offset jointly with the lane geometry; return the estimate and a per-row shift.

    With ``cfg.joint_estimate`` set, the stored estimate is applied instead (for the lane and section scopes
    given only ``delta_global``, the global stage is skipped and only the lane or section stage is estimated).

    Args:
        df: Projected rows (``pos_lon``, ``pos_lat`` [m], ``class``) of one direction.
        cfg: ``PerspectiveParams`` (``joint_*`` parameters; the section ``perspective`` of the configuration has
            the same attributes).
        lanes_cfg: Window size and step, lane count, zones and priors (``LaneSettings``; e.g. the configuration
            section ``lanes``).
        align_cfg: ``AlignmentParams`` (profile settings; the car-only profile is used here; or the configuration
            section ``alignment``).

    Returns:
        A dict with ``scope``, ``applied``, ``shift`` (array [m] to subtract from ``pos_lat`` of every row; 0 for
        non-HGVs) and ``runtime_s`` [s]; when estimated also ``windows``, ``delta_global`` [m],
        ``outer_iterations``, ``modes``, ``mode_by_posterior``, optionally ``profile`` / ``profile_diagnosis``,
        and per scope ``delta_lane``, ``delta_bar``, ``lane_start``, ``lane_modes``, ``hgv_lane_share``,
        ``lane_max_convergence_m`` (lane) or ``delta_section`` (piecewise); from a stored estimate ``source``
        and its ``delta*`` entries; with fewer than 30 HGV rows ``applied = False`` and ``reason``.
    """
    start = time.perf_counter()
    priors = {"eta": lanes_cfg.gmm_prior_eta_m, "kappa": lanes_cfg.gmm_prior_kappa, "nu": lanes_cfg.gmm_prior_nu,
              "varsigma2": lanes_cfg.gmm_prior_varsigma2_m2}  # fmt: skip
    cls = df[C.CLASS].astype(str).to_numpy() if C.CLASS in df.columns else np.full(len(df), "Car")
    is_hgv, is_car = np.isin(cls, HGV_CLASSES), np.isin(cls, CAR_CLASSES)
    if is_hgv.sum() < 30:
        return {"scope": cfg.joint_offset_scope, "applied": False, "reason": "fewer than 30 HGV rows",
                "shift": np.zeros(len(df)), "runtime_s": time.perf_counter() - start}  # fmt: skip
    aligned, _ = align_to_lower_bound(
        df, km_step=align_cfg.km_step, smoothing_sigma_m=align_cfg.smoothing_sigma_m, quantile=align_cfg.quantile,
        target_offset_m=align_cfg.target_offset_m, edge_freeze_m=align_cfg.edge_freeze_m,
        aux_lane_zones=lanes_cfg.auxiliary_lane_zones, lane_count_zones=lanes_cfg.lane_count_zones,
        n_main_lanes=lanes_cfg.n_main_lanes, lane_width_m=lanes_cfg.gmm_prior_eta_m, profile_classes=list(CAR_CLASSES),
    )  # fmt: skip
    s = aligned[C.POS_LON].to_numpy(dtype=float)
    d = aligned[C.POS_LAT].to_numpy(dtype=float)
    exclude = np.zeros(len(df), dtype=bool)
    for zone in lanes_cfg.auxiliary_lane_zones or []:
        exclude |= zone.contains(s)
    windows = _windows(s, d, is_hgv, is_car, lanes_cfg.lon_step_m, lanes_cfg.window_size_m, lanes_cfg.n_main_lanes,
                       lanes_cfg.lane_count_zones, exclude)  # fmt: skip
    for w in windows:
        w["v0"] = hgv_lane_start_weights(w["k"], cfg.joint_hgv_exclude_left_lane)
    weight = lanes_cfg.lon_step_m / lanes_cfg.window_size_m  # every point lies in size/step windows
    alpha = cfg.joint_hgv_lane_alpha
    tau = cfg.joint_tau_m
    result: dict[str, Any] = {"scope": cfg.joint_offset_scope, "windows": len(windows), "applied": True}
    est = dict(cfg.joint_estimate or {})
    lane_from_global = (
        cfg.joint_offset_scope in ("lane", "piecewise")
        and not ({"delta_lane", "delta_section"} & set(est))
        and "delta_global" in est
    )
    if est and not lane_from_global:  # estimate of an earlier run (e.g. the same direction, other Step 5)
        result.update(_apply_fixed(cfg, s, d, is_hgv, windows, priors, alpha))
        result["runtime_s"] = time.perf_counter() - start
        return result

    # global offset: alternating refinement (window fits at fixed delta -> closed-form update), started at
    # the maximum of the profile log posterior or, without the profile, from several start values, each
    # refined to convergence before the posteriors are compared (a coarse comparison picks wrong modes)
    def refine(delta0: float) -> tuple[float, float, list[Any], int]:  # Any: window fit dicts
        """Refine the global offset by alternating window fits at fixed delta and its closed-form update.

        Args:
            delta0: Start value of the offset [m].

        Returns:
            ``(delta, log posterior, window fits, iterations)``: the converged offset [m], its log posterior
            including the prior of delta, the fit dict of every window and the number of outer iterations.
        """
        inits: list[Any]  # Any: window fit dicts (None before the first fit)
        delta, inits, n_iter = float(delta0), [None] * len(windows), 0
        for n_iter in range(1, cfg.joint_max_outer + 1):
            num = den = total = 0.0
            for j, w in enumerate(windows):
                f = _fit_window(w, delta, priors, alpha, init=inits[j])
                inits[j] = f
                num += weight * float(np.sum(f["stat_num"]))
                den += weight * float(np.sum(f["stat_den"]))
                total += weight * f["log_posterior"]
            new = num / (den + 1.0 / tau**2)
            done = abs(new - delta) < cfg.joint_tol_m
            delta = new
            if done:
                break
        total = sum(
            weight * _fit_window(w, delta, priors, alpha, init=inits[j])["log_posterior"] for j, w in enumerate(windows)
        )  # noqa: E501
        return delta, total - delta**2 / (2 * tau**2), inits, n_iter

    if lane_from_global:  # global offset given (e.g. by the global run): only the lane/section stage is estimated
        starts = [float(est["delta_global"])]
    elif cfg.joint_profile:
        grid = np.round(
            np.arange(-cfg.joint_profile_range_m, cfg.joint_profile_range_m + EPS_RANGE_M, cfg.joint_profile_step_m), 4
        )  # noqa: E501
        prof = profile_log_posterior(windows, grid, priors, tau, alpha, weight)
        result["profile"] = {"delta": grid.tolist(), "log_posterior": np.round(prof - prof.max(), 3).tolist()}
        result["profile_diagnosis"] = profile_diagnosis(grid, prof)
        starts = result["profile_diagnosis"]["local_maxima"][:4]
    else:
        starts = [-2.0, -1.0, 0.0, 1.0, 2.0]
    runs = [refine(d0) for d0 in starts]
    # candidates converging to the same mode (within 0.25 m) are merged, the best posterior kept
    order = sorted(range(len(runs)), key=lambda i: -runs[i][1])
    kept: list[int] = []
    for i in order:
        if all(abs(runs[i][0] - runs[j][0]) > 0.25 for j in kept):
            kept.append(i)
    starts, runs = [starts[i] for i in kept], [runs[i] for i in kept]
    # mode choice: "lane j with delta" and "lane j+1 with delta - dmu" fit equally well where the road is
    # homogeneous, so the posterior difference comes from a few distorted windows (road ends) and says
    # little. Candidates within joint_mode_tie_nats per HGV point of the best are treated as equivalent;
    # among them the reading with the largest HGV share in the right lane is kept (keep-right rule).
    n_hgv = weight * sum(len(w["y_hgv"]) for w in windows)
    best_lp = max(r[1] for r in runs)
    modes = []
    for d0, r in zip(starts, runs):
        share = _right_lane_share(r[2], weight)
        tie = (best_lp - r[1]) / max(n_hgv, 1.0) < cfg.joint_mode_tie_nats
        modes.append({"start": d0, "delta": round(float(r[0]), 3), "log_posterior": round(float(r[1] - best_lp), 2),
                      "right_lane_share": round(share, 3), "equivalent": bool(tie)})  # fmt: skip
    pick = max(range(len(runs)), key=lambda i: (modes[i]["equivalent"], modes[i]["right_lane_share"], runs[i][1]))
    delta, _, inits, n_outer = runs[pick]
    result["delta_global"] = float(delta)
    result["outer_iterations"] = n_outer
    result["modes"] = modes
    result["mode_by_posterior"] = bool(runs[pick][1] == best_lp)
    shift = np.where(is_hgv, delta, 0.0)
    fits = inits
    if cfg.joint_offset_scope == "lane":
        k = lanes_cfg.max_main_lanes()
        lt = cfg.joint_lane_tau_m
        # separation constraint: displaced HGV centres of adjacent lanes at least joint_lane_min_sep_m apart,
        # i.e. delta_j - delta_{j+1} <= dmu - min_sep (excludes converging offsets that fit one HGV lane as two)
        dmu = float(np.mean([f["dmu"] for f in inits]))
        gap = np.inf if cfg.joint_lane_min_sep_m is None else dmu - cfg.joint_lane_min_sep_m
        result["lane_max_convergence_m"] = None if np.isinf(gap) else round(gap, 3)

        def refine_lane(dk0: FloatArray) -> tuple[FloatArray, float, list[Any], float]:  # Any: window fit dicts
            """Refine the lane offsets by alternating window fits and the constrained hierarchical update.

            Args:
                dk0: Start values of the lane offsets [m], rightmost lane first.

            Returns:
                ``(delta_k, delta_bar, window fits, log posterior)``: the lane offsets [m], their mean level
                ``delta_bar`` [m], the fit dict of every window and the log posterior including both priors.
            """
            dk, dbar, fits_l = np.asarray(dk0, dtype=float).copy(), float(np.mean(dk0)), list(inits)
            for _ in range(cfg.joint_max_outer):
                num, den = np.zeros(k), np.zeros(k)
                for j, w in enumerate(windows):
                    f = _fit_window(w, dk[: w["k"]], priors, alpha, init=fits_l[j])
                    fits_l[j] = f
                    num[: w["k"]] += weight * f["stat_num"]
                    den[: w["k"]] += weight * f["stat_den"]
                new = dk.copy()
                for _ in range(50):
                    prec = den + 1.0 / lt**2
                    new = _separate((num + dbar / lt**2) / prec, prec, gap)
                    dbar = float(new.sum() / lt**2 / (k / lt**2 + 1.0 / tau**2))
                done = np.max(np.abs(new - dk)) < cfg.joint_tol_m
                dk = new
                if done:
                    break
            fits_l = [_fit_window(w, dk[: w["k"]], priors, alpha, init=fits_l[j]) for j, w in enumerate(windows)]
            lp = sum(weight * f["log_posterior"] for f in fits_l)
            lp -= float(np.sum((dk - dbar) ** 2)) / (2 * lt**2) + dbar**2 / (2 * tau**2)
            return dk, dbar, fits_l, lp

        # two starts, refined to convergence and compared by the posterior: the global estimate in every lane
        # and the pooled free per-window lane fits (needed for lane offsets of opposite sign)
        free = _separate(_lane_start(windows, k, delta, priors, alpha, tau, lt), np.ones(k), gap)
        result["lane_start"] = free.tolist()
        lane_runs = [refine_lane(np.full(k, delta)), refine_lane(free)]
        # same mode rule as for the global offset: equivalent fits -> larger right-lane HGV share
        best = max(r[3] for r in lane_runs)
        lane_modes = [{"delta": np.round(r[0], 3).tolist(), "log_posterior": round(float(r[3] - best), 2),
                       "right_lane_share": round(_right_lane_share(r[2], weight), 3),
                       "equivalent": bool((best - r[3]) / max(n_hgv, 1.0) < cfg.joint_mode_tie_nats)}
                      for r in lane_runs]  # fmt: skip
        result["lane_modes"] = lane_modes
        rank = [(m["equivalent"], m["right_lane_share"], r[3]) for m, r in zip(lane_modes, lane_runs)]
        pick = max(range(len(lane_runs)), key=rank.__getitem__)
        dk, dbar, inits, _ = lane_runs[pick]
        fits = inits
        result["delta_lane"] = dk.tolist()
        result["delta_bar"] = dbar
        den = np.zeros(k)
        for f in fits:
            den[: len(f["stat_den"])] += f["stat_den"]
        result["hgv_lane_share"] = (den / max(den.sum(), EPS)).tolist()
        shift = np.where(is_hgv, _lane_shift(s, d, windows, fits, dk), 0.0)
    elif cfg.joint_offset_scope == "piecewise":
        L = cfg.joint_section_m
        edges = np.arange((np.nanmin(s) // L) * L, np.nanmax(s) + L, L)
        n_sec = len(edges) - 1
        sec_of = np.clip(np.searchsorted(edges, [w["centre"] for w in windows], side="right") - 1, 0, n_sec - 1)
        dm = np.full(n_sec, delta)
        for _ in range(cfg.joint_max_outer):
            num, den = np.zeros(n_sec), np.zeros(n_sec)
            for j, w in enumerate(windows):
                f = _fit_window(w, float(dm[sec_of[j]]), priors, alpha, init=inits[j])
                inits[j] = f
                num[sec_of[j]] += weight * float(np.sum(f["stat_num"]))
                den[sec_of[j]] += weight * float(np.sum(f["stat_den"]))
            A = np.diag(den + 1.0 / tau**2)
            ts = cfg.joint_smooth_tau_m
            for m in range(n_sec - 1):
                A[m, m] += 1 / ts**2
                A[m + 1, m + 1] += 1 / ts**2
                A[m, m + 1] -= 1 / ts**2
                A[m + 1, m] -= 1 / ts**2
            new = np.linalg.solve(A, num)
            done = np.max(np.abs(new - dm)) < cfg.joint_tol_m
            dm = new
            if done:
                break
        centres = (edges[:-1] + edges[1:]) / 2
        result["delta_section"] = {"centre_m": centres.tolist(), "delta": dm.tolist()}
        shift = np.where(is_hgv, np.interp(s, centres, dm), 0.0)
    result["shift"] = shift
    result["runtime_s"] = time.perf_counter() - start
    return result


def _apply_fixed(
    cfg: PerspectiveParams,
    s: FloatArray,
    d: FloatArray,
    is_hgv: npt.NDArray[np.bool_],
    windows: Sequence[Window],
    priors: Mapping[str, Any],
    alpha: float,
) -> dict[str, Any]:  # Any: the stored estimates and the shift array
    """Return the shift from a fixed estimate (``cfg.joint_estimate``).

    The estimate (``delta_global``, ``delta_lane`` or ``delta_section``) has the layout of the run metadata. The
    lane scope needs the window geometry at the fixed lane offsets (one fit per window) to find the lane of every
    HGV row.
    """
    est = dict(cfg.joint_estimate)  # type: ignore[arg-type]  # only called with a stored estimate
    out = {"source": "config", **{k: v for k, v in est.items() if k.startswith("delta")}}
    if cfg.joint_offset_scope == "lane" and est.get("delta_lane") is not None:
        dk = np.asarray(est["delta_lane"], dtype=float)
        fits = [_fit_window(w, dk[: w["k"]], priors, alpha) for w in windows]
        out["shift"] = np.where(is_hgv, _lane_shift(s, d, windows, fits, dk), 0.0)
    elif cfg.joint_offset_scope == "piecewise" and est.get("delta_section") is not None:
        sec = est["delta_section"]
        out["shift"] = np.where(is_hgv, np.interp(s, sec["centre_m"], sec["delta"]), 0.0)
    else:
        out["shift"] = np.where(is_hgv, float(est["delta_global"]), 0.0)
    return out


def _lane_start(
    windows: Sequence[Window],
    k: int,
    delta: float,
    priors: Mapping[str, Any],
    alpha: float,
    tau: float,
    lane_tau: float,
) -> FloatArray:
    """Return the start values of the lane offsets [m] from free per-window fits.

    Every window is fitted freely (lane offsets estimated, multi-start over {-1.5, 0, +1.5}^k and the global
    estimate); the results are pooled precision-weighted over the windows (lanes without HGVs keep ``delta``).
    Starting the outer loop from the global estimate alone stays in the "all HGVs in lane 1" mode when the lane
    offsets have opposite signs.
    """
    import itertools

    num, den = np.zeros(k), np.zeros(k)
    starts = [np.full(k, delta)] + [np.array(c, dtype=float) for c in itertools.product((-1.5, 0.0, 1.5), repeat=k)]
    # the start only has to find the right mode: thinned windows (2000 points of the larger class)
    for w in _subsample(windows, 2000):
        kw = w["k"]
        base = fit_restricted_gmm(w["y_car"], kw, **priors)
        best: Any = None  # Any: the best window fit dict (always set below)
        seen: set[tuple[Any, ...]] = set()
        for st in starts:
            key = tuple(np.round(st[:kw], 3))
            if key in seen or (w["v0"][-1] == 0 and len(seen) and key[:-1] in {s_[:-1] for s_ in seen}):
                continue  # duplicate, or differs only in the offset of an excluded (HGV-free) left lane
            seen.add(key)
            init = {"mu": base["mu"], "dmu": base["dmu"], "sigma2": base["sigma2"], "sigma2_h": base["sigma2"],
                    "w": np.asarray(base["weights"]), "v": w["v0"], "delta": st[:kw]}  # fmt: skip
            f = fit_restricted_gmm_joint(w["y_car"], w["y_hgv"], kw, lane_offsets=True, lane_tau=lane_tau, tau=tau,
                                         alpha=right_lane_alpha(kw, alpha) if alpha else None, init=init, tol=WINDOW_FIT_TOL, **priors)  # fmt: skip  # noqa: E501
            if best is None or f["log_posterior"] > best["log_posterior"]:
                best = f
        num[:kw] += best["stat_den"] * np.asarray(best["delta"])
        den[:kw] += best["stat_den"]
    return np.where(den > 0, num / np.maximum(den, EPS), delta)


def _right_lane_share(fits: Sequence[dict[str, Any]], weight: float) -> float:
    """Return the share of the HGV points in the right lane (pooled E-step counts of the window fits)."""
    num = den = 0.0
    for f in fits:
        m = np.asarray(f["stat_den"]) * f["sigma2_h"]  # stat_den = m_j / sigma2_h
        num += weight * float(m[0])
        den += weight * float(m.sum())
    return num / den if den > 0 else 0.0


def _separate(x: FloatArray, weight: FloatArray, gap: float) -> FloatArray:
    """Project ``x`` onto ``x_j - x_{j+1} <= gap`` by weighted least squares.

    Pool-adjacent-violators on ``u_j = x_j + j * gap``, which must be non-decreasing; ``x`` unchanged for an
    infinite ``gap``.
    """
    if np.isinf(gap):
        return np.asarray(x, dtype=float)
    j = np.arange(len(x))
    blocks = []  # [value, weight, size]
    for u, wt in zip(np.asarray(x, dtype=float) + j * gap, weight):
        blocks.append([u, float(wt), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            u2, w2, n2 = blocks.pop()
            u1, w1, n1 = blocks.pop()
            blocks.append([(u1 * w1 + u2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    u = np.concatenate([np.full(n, v) for v, _, n in blocks])
    return u - j * gap


def _lane_shift(
    s: FloatArray,
    d: FloatArray,
    windows: Sequence[Window],
    fits: Sequence[dict[str, Any]],
    dk: FloatArray,
) -> FloatArray:
    """Return per row the offset [m] of the lane whose displaced centre ``mu_j(s) + delta_j`` is nearest.

    The window geometry (``mu``, ``dmu``) is interpolated along ``s``.
    """
    centres = np.array([w["centre"] for w in windows])
    k = len(dk)
    mu = np.array([f["mu"] for f in fits])
    dmu = np.array([f["dmu"] for f in fits])
    mu_s, dmu_s = np.interp(s, centres, mu), np.interp(s, centres, dmu)
    cand = mu_s[:, None] + np.arange(k)[None, :] * dmu_s[:, None] + np.asarray(dk)[None, :]
    lane = np.argmin(np.abs(d[:, None] - cand), axis=1)
    return np.asarray(dk)[lane]


__all__ = ["estimate_joint_offset", "profile_log_posterior", "profile_diagnosis", "right_lane_alpha"]


# --- joint car/HGV restricted mixture ---


def joint_log_posterior(y_car: npt.ArrayLike, y_hgv: FloatArray, p: dict[str, Any], k: int, eta: float = 3.75,
                        kappa: float = 100.0, nu: float = 3.0, varsigma2: float = 0.25, delta_prior_mean: float = 0.0,
                        tau: float = 1.5, lane_tau: float | None = None,
                        alpha: npt.ArrayLike | None = None) -> float:  # fmt: skip
    """Return the log posterior (up to constants) of the joint car/HGV restricted mixture.

    See ``fit_restricted_gmm_joint`` for the model.

    Args:
        y_car: Lateral positions of the cars [m].
        y_hgv: Lateral positions of the HGVs [m].
        p: Parameters (``mu``, ``dmu``, ``sigma2``, ``sigma2_h``, ``w``, ``v``, ``delta``, optionally
            ``delta_bar``), as returned by ``fit_restricted_gmm_joint``.
        k: Number of lanes.
        eta: Prior mean of the lane spacing [m].
        kappa: Prior strength of the lane spacing.
        nu: Degrees of freedom of the inverse-gamma variance prior.
        varsigma2: Scale of the inverse-gamma variance prior [m^2].
        delta_prior_mean: Prior mean of the offset [m].
        tau: Prior standard deviation of the offset (or of ``delta_bar``) [m].
        lane_tau: Prior standard deviation of the lane offsets around ``delta_bar`` [m]; None for one offset.
        alpha: Dirichlet parameters of the HGV lane weights; None for none.

    Returns:
        The log posterior.
    """
    c = np.arange(k, dtype=float)
    mu_j = p["mu"] + c * p["dmu"]
    delta = np.broadcast_to(np.asarray(p["delta"], dtype=float), (k,))
    lc = np.log(np.maximum(p["w"], LOG_FLOOR))[None, :] + _normal_logpdf(
        np.asarray(y_car)[:, None], mu_j[None, :], p["sigma2"]
    )  # noqa: E501
    lh = np.log(np.maximum(p["v"], LOG_FLOOR))[None, :] + _normal_logpdf(
        np.asarray(y_hgv)[:, None], (mu_j + delta)[None, :], p["sigma2_h"]
    )  # noqa: E501
    out = np.logaddexp.reduce(lc, axis=1).sum() + (np.logaddexp.reduce(lh, axis=1).sum() if len(y_hgv) else 0.0)
    s2, s2h = p["sigma2"], p["sigma2_h"]
    out += -(nu / 2 + 1.5) * np.log(s2) - (varsigma2 + kappa * (p["dmu"] - eta) ** 2) / (2 * s2)
    out += -(nu / 2 + 1) * np.log(s2h) - varsigma2 / (2 * s2h)
    if lane_tau is None:
        out += -((float(delta[0]) - delta_prior_mean) ** 2) / (2 * tau**2)
    else:
        dbar = p.get("delta_bar", float(np.mean(delta)))
        out += -np.sum((delta - dbar) ** 2) / (2 * lane_tau**2) - (dbar - delta_prior_mean) ** 2 / (2 * tau**2)
    if alpha is not None:
        out += float(np.sum((np.asarray(alpha, dtype=float) - 1) * np.log(np.maximum(p["v"], LOG_FLOOR))))
    return float(out)


def fit_restricted_gmm_joint(
    y_car: npt.ArrayLike,
    y_hgv: npt.ArrayLike,
    k: int,
    eta: float = 3.75,
    kappa: float = 100.0,
    nu: float = 3.0,
    varsigma2: float = 0.25,
    delta: float | FloatArray | None = None,
    delta_prior_mean: float = 0.0,
    tau: float = 1.5,
    lane_offsets: bool = False,
    lane_tau: float = 0.5,
    alpha: npt.ArrayLike | None = None,
    init: dict[str, Any] | None = None,  # Any: floats and arrays as in the result
    max_iter: int = 300,
    tol: float = 1e-7,
) -> dict[str, Any]:  # Any: floats and arrays
    """Fit the lane geometry and the HGV lateral offset jointly by MAP (restricted GMM).

    Cars: ``p(d) = sum_j w_j N(d | mu_j, sigma2)``, HGVs: ``p(d) = sum_j v_j N(d | mu_j + delta_j, sigma2_h)``
    with ``mu_j = mu + (j - 1) dmu`` (Chen & Krumm 2010) and either one offset ``delta_j = delta`` or one
    per lane. Priors: as ``fit_restricted_gmm`` for ``mu``, ``dmu``, ``sigma2``; the same inverse-gamma
    prior for ``sigma2_h``; ``delta ~ N(delta_prior_mean, tau^2)``, or per lane
    ``delta_j ~ N(delta_bar, lane_tau^2)``, ``delta_bar ~ N(delta_prior_mean, tau^2)``; optionally a
    Dirichlet(``alpha``) prior on the HGV lane weights ``v`` (``None`` = uniform).

    ECM (each conditional M-step maximises the log posterior exactly, so it increases monotonically):

    * E-step per class: ``g_ij ∝ w_j N(d_i | mu_j, sigma2)`` (cars), ``h_ij ∝ v_j N(d_i | mu_j + delta_j,
      sigma2_h)`` (HGVs); ``n_j = sum_i g_ij``, ``m_j = sum_i h_ij``.
    * ``w_j = n_j / n_car``; ``v_j = (m_j + alpha_j - 1) / (n_hgv + sum(alpha - 1))``.
    * ``(mu, dmu)`` from the weighted 2x2 system with car precisions ``1/sigma2``, HGV precisions
      ``1/sigma2_h`` on ``d_i - delta_j``, and the ``dmu`` prior ``kappa / sigma2``.
    * ``delta = (sum_ij h_ij (d_i - mu_j) / sigma2_h + delta_prior_mean / tau^2) / (n_hgv / sigma2_h + 1 / tau^2)``;
      per lane ``delta_j = (sum_i h_ij (d_i - mu_j) / sigma2_h + delta_bar / lane_tau^2) / (m_j / sigma2_h
      + 1 / lane_tau^2)``, ``delta_bar = (sum_j delta_j / lane_tau^2 + delta_prior_mean / tau^2) /
      (k / lane_tau^2 + 1 / tau^2)``.
    * ``sigma2 = (varsigma2 + kappa (dmu - eta)^2 + SS_car) / (n_car + nu + 3)``;
      ``sigma2_h = (varsigma2 + SS_hgv) / (n_hgv + nu + 2)``.

    Args:
        y_car: Lateral positions of the cars [m].
        y_hgv: Lateral positions of the HGVs [m].
        k: Number of main lanes.
        eta: Prior mean of the lane spacing [m].
        kappa: Prior strength of the lane spacing.
        nu: Degrees of freedom of the inverse-gamma variance priors.
        varsigma2: Scale of the inverse-gamma variance priors [m^2].
        delta: None = estimate (scalar or per lane); a scalar or a length-``k`` array [m] = fixed (the fit then
            also returns the sufficient statistics of the offset update for an outer loop).
        delta_prior_mean: Prior mean of the offset [m].
        tau: Prior standard deviation of the offset (or of ``delta_bar``) [m].
        lane_offsets: Estimate one offset per lane (hierarchical prior) instead of one offset.
        lane_tau: Prior standard deviation of the lane offsets around ``delta_bar`` [m].
        alpha: Dirichlet parameters of the HGV lane weights; None = uniform prior.
        init: Start values (``mu``, ``dmu``, ``sigma2``, ``sigma2_h``, ``w``, ``v``, ``delta``); None starts from a
            restricted fit of the cars (of all points with fewer than 10 cars).
        max_iter: Maximum number of ECM iterations.
        tol: Stopping tolerance on the relative change of the log posterior [-].

    Returns:
        A dict with ``mu``, ``dmu`` [m], ``sigma2``, ``sigma2_h`` [m^2], ``w``, ``v`` (lane weights of cars and
        HGVs, rightmost lane first), ``delta`` [m] (array with ``lane_offsets`` or an array-valued fixed offset,
        else a float), ``delta_bar``, ``means`` [m], ``log_posterior`` (of the last converged E-step), ``n_iter``,
        the offset statistics ``stat_num`` / ``stat_den`` per lane (``sum_i h_ij (d_i - mu_j) / sigma2_h``,
        ``m_j / sigma2_h``) and ``hgv_lane`` (most probable lane index per HGV).
    """
    yc = np.asarray(y_car, dtype=float).ravel()
    yh = np.asarray(y_hgv, dtype=float).ravel()
    nc, nh = len(yc), len(yh)
    c = np.arange(k, dtype=float)
    fixed = delta is not None
    a = None if alpha is None else np.asarray(alpha, dtype=float)
    if init is None:
        base = fit_restricted_gmm(
            yc if nc >= 10 else np.r_[yc, yh], k, eta=eta, kappa=kappa, nu=nu, varsigma2=varsigma2
        )
        mu, dmu, s2 = base["mu"], base["dmu"], base["sigma2"]
        w = np.asarray(base["weights"], dtype=float)
        v = np.full(k, 1.0 / k)
        s2h = s2
        d = np.zeros(k) if not fixed else np.broadcast_to(np.asarray(delta, dtype=float), (k,)).copy()
    else:
        mu, dmu, s2, s2h = init["mu"], init["dmu"], init["sigma2"], init["sigma2_h"]
        w, v = np.asarray(init["w"], dtype=float), np.asarray(init["v"], dtype=float)
        d = np.broadcast_to(np.asarray(delta if fixed else init["delta"], dtype=float), (k,)).copy()
    dbar = float(np.mean(d))
    prev = -np.inf
    for it in range(1, max_iter + 1):
        mu_j = mu + c * dmu
        lg = np.log(np.maximum(w, LOG_FLOOR))[None, :] + _normal_logpdf(yc[:, None], mu_j[None, :], s2)
        ng = np.logaddexp.reduce(lg, axis=1)
        g = np.exp(lg - ng[:, None])
        if nh:
            lh = np.log(np.maximum(v, LOG_FLOOR))[None, :] + _normal_logpdf(yh[:, None], (mu_j + d)[None, :], s2h)
            nhh = np.logaddexp.reduce(lh, axis=1)
            h = np.exp(lh - nhh[:, None])
        else:
            nhh, h = np.zeros(0), np.zeros((0, k))
        # log posterior from the E-step normalisers (equals joint_log_posterior; a fixed offset has no
        # prior contribution inside the window fit)
        lp = float(ng.sum() + nhh.sum())
        lp += -(nu / 2 + 1.5) * np.log(s2) - (varsigma2 + kappa * (dmu - eta) ** 2) / (2 * s2)
        lp += -(nu / 2 + 1) * np.log(s2h) - varsigma2 / (2 * s2h)
        if not fixed:
            if lane_offsets:
                lp += -float(np.sum((d - dbar) ** 2)) / (2 * lane_tau**2)
                lp += -((dbar - delta_prior_mean) ** 2) / (2 * tau**2)
            else:
                lp += -((float(d[0]) - delta_prior_mean) ** 2) / (2 * tau**2)
        if a is not None:
            lp += float(np.sum((a - 1) * np.log(np.maximum(v, LOG_FLOOR))))
        if abs(lp - prev) <= tol * max(1.0, abs(lp)):
            break
        prev = lp
        # M-step (conditional maximisations)
        nj, mj = g.sum(axis=0), h.sum(axis=0)
        w = nj / max(nc, 1)
        if a is None:
            v = mj / max(nh, 1) if nh else np.full(k, 1.0 / k)
        else:
            v = np.maximum(mj + a - 1, EPS)
            v = v / v.sum()
        sc, sh = g.T @ yc, h.T @ yh
        pc, ph = 1.0 / s2, 1.0 / s2h
        n_eff = pc * nj + ph * mj
        s_eff = pc * sc + ph * (sh - mj * d)
        A = np.array([[n_eff.sum(), (c * n_eff).sum()], [(c * n_eff).sum(), (c**2 * n_eff).sum() + kappa * pc]])
        b = np.array([s_eff.sum(), (c * s_eff).sum() + kappa * pc * eta])
        mu, dmu = np.linalg.solve(A, b)
        mu_j = mu + c * dmu
        num = (sh - mj * mu_j) * ph  # sum_i h_ij (d_i - mu_j) / sigma2_h
        den = mj * ph
        if not fixed:
            if lane_offsets:
                for _ in range(20):  # coordinate ascent on (delta_j, delta_bar), converges in a few rounds
                    d = (num + dbar / lane_tau**2) / (den + 1.0 / lane_tau**2)
                    dbar = float((d.sum() / lane_tau**2 + delta_prior_mean / tau**2) / (k / lane_tau**2 + 1.0 / tau**2))
            else:
                d = np.full(k, (num.sum() + delta_prior_mean / tau**2) / (den.sum() + 1.0 / tau**2))
                dbar = float(d[0])
        resc = yc[:, None] - mu_j[None, :]
        s2 = (varsigma2 + kappa * (dmu - eta) ** 2 + float((g * resc**2).sum())) / (nc + nu + 3.0)
        if nh:
            resh = yh[:, None] - (mu_j + d)[None, :]
            s2h = (varsigma2 + float((h * resh**2).sum())) / (nh + nu + 2.0)
    mu_j = mu + c * dmu
    if nh:
        lh = np.log(np.maximum(v, LOG_FLOOR))[None, :] + _normal_logpdf(yh[:, None], (mu_j + d)[None, :], s2h)
        h = np.exp(lh - np.logaddexp.reduce(lh, axis=1)[:, None])
    mj = h.sum(axis=0)
    return {
        "mu": float(mu), "dmu": float(dmu), "sigma2": float(s2), "sigma2_h": float(s2h), "w": w, "v": v,
        "delta": d.copy() if (lane_offsets or (fixed and np.ndim(delta))) else float(d[0]), "delta_bar": dbar,  # type: ignore[arg-type]  # delta is set when fixed
        "means": mu_j, "log_posterior": float(prev), "n_iter": it,
        "stat_num": (h.T @ yh - mj * mu_j) / s2h if nh else np.zeros(k), "stat_den": mj / s2h if nh else np.zeros(k),
        "hgv_lane": h.argmax(axis=1) if nh else np.zeros(0, dtype=int),
    }  # fmt: skip
