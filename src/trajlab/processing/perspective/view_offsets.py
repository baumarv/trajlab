# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""One empirical HGV offset per camera view (``class_offset_empirical_view``, the method of the ANT 2027 paper).

``estimate_view_offsets`` finds the view boundaries (configured, tracking seams or steps of the HGV band, ``views``),
starts every view from the HGV band, iterates the residual HGV-minus-car offset on diagnostic passes
(``offset_table``) and picks the reading ``delta`` or ``delta +- dmu`` by the share of HGVs near a car lane centre
and the keep-right share.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.processing.perspective.correction import apply_constant_class_offset
from trajlab.processing.perspective.model import class_offsets
from trajlab.road_layout import LaneLayout
from trajlab.typing import TrackFrame

if TYPE_CHECKING:
    from trajlab.processing.perspective.hgv_offsets import PerspectiveParams


def offset_table(df: TrackFrame, label_lanes: Callable[[TrackFrame], TrackFrame], min_points: int) -> pd.DataFrame:
    """Return the HGV-minus-car offsets per lane and 50 m bin (``class_offsets``) of a diagnostic pass.

    Args:
        df: Samples to label (a copy is passed to ``label_lanes``).
        label_lanes: The diagnostic pass: returns the samples with ``lane_fixed``.
        min_points: Minimum rows per class, lane and bin.

    Returns:
        The offset table of ``class_offsets``.
    """
    return class_offsets(label_lanes(df.copy()), min_points=min_points)


def estimate_view_offsets(
    df: TrackFrame,
    p: PerspectiveParams,
    layout: LaneLayout,
    priors: Mapping[str, float],
    label_lanes: Callable[[TrackFrame], TrackFrame],
) -> tuple[TrackFrame, dict[str, Any]]:  # Any: the estimate (lists, dicts and numbers)
    """Apply ``class_offset_empirical_view``: one iterated empirical HGV offset per camera view.

    The views come from the configuration, the tracking seams or the HGV band (``views``); per view the offset is
    started from the band, iterated on diagnostic passes and its reading (``delta`` or ``delta +- dmu``) chosen by
    the share of HGVs near a car lane centre and the keep-right share.

    Args:
        df: Projected samples with ``pos_lon``, ``pos_lat`` [m], ``class``, ``id`` and ``datum``.
        p: Settings of the correction (the ``view_*`` fields, ``max_iter``, ``tol_m``, ``min_points``).
        layout: Number of main lanes and the auxiliary-lane zones.
        priors: Priors of the restricted GMM (``eta`` [m], ``kappa``, ``nu``, ``varsigma2`` [m^2]).
        label_lanes: The diagnostic pass: returns the samples with ``lane_fixed`` (see ``correct_perspective``).

    Returns:
        The corrected samples and the estimate (the ``perspective`` record of the run metadata).
    """
    from trajlab.analysis.quality.lane_metrics import HGV_CLASSES, MOTORCYCLE_CLASSES, class_group
    from trajlab.processing.perspective import views as V

    s = df[C.POS_LON].to_numpy(dtype=float)
    d = df[C.POS_LAT].to_numpy(dtype=float)
    if p.view_boundaries_m is not None and p.view_offsets_m is not None:  # estimate of an earlier run
        hgv = df[C.CLASS].map(lambda c: class_group(c, HGV_CLASSES, MOTORCYCLE_CLASSES)).eq("hgv").to_numpy()
        bounds = sorted(float(b) for b in p.view_boundaries_m)
        out = df.copy()
        out[C.POS_LAT] = d - np.where(hgv, V.view_shift(s, bounds, list(p.view_offsets_m), p.view_blend_m), 0.0)
        return out, {"applied": True, "source": "config", "view_boundaries_m": bounds,
                     "offset_view_m": list(p.view_offsets_m)}  # fmt: skip
    groups = (
        df[C.CLASS].map(lambda c: class_group(c, HGV_CLASSES, MOTORCYCLE_CLASSES)) if C.CLASS in df.columns else None
    )
    is_hgv = (groups == "hgv").to_numpy() if groups is not None else np.zeros(len(df), dtype=bool)
    is_car = (groups == "car").to_numpy() if groups is not None else np.ones(len(df), dtype=bool)
    k = layout.n_main_lanes
    prof = V.hgv_band_profile(s, d, is_car, is_hgv, k, bin_m=p.view_bin_m, priors=dict(priors))
    band = V.unwrap_band(prof, k)
    t_ns = pd.to_datetime(df[C.TIME]).astype("datetime64[ns]").astype("int64").to_numpy()
    seams = V.seam_boundaries(V.seam_evidence(df[C.ID].to_numpy(), t_ns, s, d))
    if p.view_boundaries_m is not None:
        bounds, source = sorted(float(b) for b in p.view_boundaries_m), "config"
    elif p.view_detection == "seams":
        bounds, source = seams, "seams"
    else:
        bounds, source = V.band_boundaries(prof, band, p.view_min_segment_m, p.view_min_jump_m), "hgv_band"
    n_v = len(bounds) + 1
    v_row, v_bin = V.view_index(s, bounds), V.view_index(prof["centre"], bounds)
    # direction-wide iterated estimate: fallback for small views and beyond the safety limit
    shift_all, hist_all = 0.0, []
    for _ in range(max(1, p.max_iter)):
        tab = offset_table(apply_constant_class_offset(df, {"hgv": shift_all}), label_lanes, p.min_points)
        r = float(tab.loc[tab["group"] == "hgv", "delta"].median()) if len(tab) else np.nan
        hist_all.append(r)
        if not np.isfinite(r):
            break
        shift_all += r
        if abs(r) < p.tol_m:
            break
    fallback = [
        bool(((v_row == v) & is_hgv).sum() < p.view_min_hgv or ((v_row == v) & is_car).sum() < p.view_min_car)
        for v in range(n_v)
    ]
    deltas = []
    for v in range(n_v):
        b = band[v_bin == v]
        start = float(np.nanmedian(b)) if np.isfinite(b).any() else shift_all
        deltas.append(shift_all if fallback[v] else start)
    # iterate the empirical residual per view (diagnostic labels on the shifted data)
    history = []
    for _ in range(max(1, p.max_iter)):
        shifted = df.copy()
        shifted[C.POS_LAT] = d - np.where(is_hgv, V.view_shift(s, bounds, deltas, p.view_blend_m), 0.0)
        tab = offset_table(shifted, label_lanes, p.min_points)
        h = tab[tab["group"] == "hgv"]
        tv = V.view_index(h["bin"].to_numpy(dtype=float), bounds)
        res = []
        for v in range(n_v):
            x = float(h.loc[tv == v, "delta"].median()) if (tv == v).any() and not fallback[v] else 0.0
            res.append(x if np.isfinite(x) else 0.0)
        history.append(res)
        deltas = [dv + rv for dv, rv in zip(deltas, res)]
        if max(abs(x) for x in res) < p.tol_m:
            break
    # readings delta and delta +- dmu: (1) share of HGV samples within 0.5 m of a car lane centre (centres
    # from the cars), (2) keep-right share (HGVs in lane 1); closer than view_ambiguous_pp: ambiguous
    b_row = np.clip(np.searchsorted(prof["edges"], s, side="right") - 1, 0, len(prof["mu"]) - 1)
    mu_r, dmu_r = prof["mu"][b_row], prof["dmu"][b_row]
    outside_aux = np.ones(len(s), dtype=bool)  # robust reading ignores the auxiliary-lane zones for lane 1
    if p.view_robust_reading:
        for z in layout.auxiliary_lane_zones:
            outside_aux &= ~((s >= z.lon_start) & (s <= z.lon_end))
    readings = []
    for v in range(n_v):
        m = (v_row == v) & is_hgv & np.isfinite(mu_r)
        dv_bins = prof["dmu"][v_bin == v]
        dmu_v = float(np.nanmedian(dv_bins)) if np.isfinite(dv_bins).any() else priors["eta"]
        cands = []
        for j in (-1, 0, 1):
            dv = deltas[v] + j * dmu_v
            x = (d[m] - dv - mu_r[m]) / dmu_r[m]
            lane = np.rint(x)
            near = np.abs(x - lane) * dmu_r[m] <= 0.5
            on_road = (lane >= 0) & (lane <= k - 1)
            keep = outside_aux[m]
            if p.view_robust_reading:
                l1 = float((lane[keep] == 0).mean()) if keep.any() else 0.0
            else:
                l1 = float((lane == 0).mean()) if m.any() else 0.0
            cands.append({"delta": float(dv), "within_0_5m": float((near & on_road).mean()) if m.any() else 0.0,
                          "lane1_share": l1})  # fmt: skip
        # keep-right plausibility first: readings that put fewer than half of the HGVs in lane 1 are
        # dropped while a plausible one exists (the centre share alone picked delta - dmu in one campaign-1a recording)
        robust_skip = False
        if p.view_robust_reading:
            # robust reading: |delta| limit (top-down drones), then skip the keep-right check when the centre criterion
            # separates the two best readings clearly
            lim = p.view_max_abs_delta_m
            cands_r = [c for c in cands if lim is None or abs(c["delta"]) <= lim] or cands
            ranked = sorted(cands_r, key=lambda c: c["within_0_5m"], reverse=True)
            robust_skip = (
                len(ranked) < 2
                or ranked[0]["within_0_5m"] - ranked[1]["within_0_5m"] >= p.view_robust_margin_pp / 100.0
            )
        else:
            cands_r = cands
        if robust_skip:
            close = [ranked[0]]
            pick = ranked[0]
        else:
            pool = [c for c in cands_r if c["lane1_share"] >= 0.5] or cands_r
            best = max(c["within_0_5m"] for c in pool)
            close = [c for c in pool if best - c["within_0_5m"] < p.view_ambiguous_pp / 100.0]
            pick = max(close, key=lambda c: c["lane1_share"])
        readings.append({"view": v, "start_m": bounds[v - 1] if v else None,
                         "end_m": bounds[v] if v < len(bounds) else None, "n_hgv": int(m.sum()),
                         "candidates": cands, "chosen_delta": pick["delta"], "ambiguous": len(close) > 1,
                         "changed_reading": abs(pick["delta"] - deltas[v]) > 0.5, "fallback": fallback[v],
                         "robust_skip": robust_skip})  # fmt: skip
        if not fallback[v]:
            deltas[v] = pick["delta"]
    limited = [bool(abs(x) > p.view_max_offset_m) for x in deltas]
    deltas = [shift_all if lim else float(x) for x, lim in zip(deltas, limited)]
    out = df.copy()
    out[C.POS_LAT] = d - np.where(is_hgv, V.view_shift(s, bounds, deltas, p.view_blend_m), 0.0)
    return out, {
        "applied": True, "source": "estimated", "view_source": source, "view_boundaries_m": bounds,
        "seam_boundaries_m": seams, "offset_view_m": deltas, "offset_m": {"hgv": shift_all},
        "residuals_m": hist_all, "view_residuals_m": history, "views": readings, "limited": limited,
        "band_profile": {"centre_m": prof["centre"].tolist(), "offset_m": np.round(band, 3).tolist()},
    }  # fmt: skip


__all__ = ["estimate_view_offsets", "offset_table"]
