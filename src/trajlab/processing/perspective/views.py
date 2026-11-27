# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Find the camera views along the road and apply an HGV offset per view.

Used by the option ``perspective.correction = "class_offset_empirical_view"``.

Drone recordings stitched from several camera views can carry a different relief displacement of tall
vehicles in every view: in one of our campaigns the HGV offset steps by up to 3.5 m at the camera seams, so
one offset per direction cannot correct it. This module finds the view boundaries along ``s`` and
provides the per-row shift for one offset per view.

Two detectors (both label-free, on the projected rows before any correction):

* ``seam_boundaries`` — tracking evidence of the camera seams: per 25 m bin the track
  starts/ends inside the section and the lateral jumps (|Δd| > 0.3 m between consecutive samples);
  bins with at least ``min_events`` and more than ``factor`` times the median bin are seam bins;
  neighbouring seam bins (gap <= ``merge_m``) form one seam at their centre.
* ``band_boundaries`` — the HGV band itself: per 50 m bin the car lane centres from a restricted GMM of
  the cars and the main peak of the HGV lateral positions relative to the lane-1 centre; the peak is
  unwrapped along ``s`` (of the readings ``p - j dmu`` the one nearest to the previous bin, starting
  with lane 1 at the upstream end) and segmented into constant pieces by binary segmentation
  (minimum segment ``min_segment_m``, minimum jump ``min_jump_m``).

Conventions: ``s`` (``pos_lon``) [m] along the travel direction, ``d`` (``pos_lat``) [m] to the left; lane 1 is
the rightmost main lane.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from trajlab.processing.lanes.geometry import fit_restricted_gmm
from trajlab.typing import FloatArray


def _clusters(centres: FloatArray, merge_m: float) -> list[float]:
    """Return the means of groups of sorted ``centres`` [m] whose neighbours are at most ``merge_m`` [m] apart."""
    if not len(centres):
        return []
    centres = np.sort(centres)
    groups, cur = [], [centres[0]]
    for c in centres[1:]:
        if c - cur[-1] <= merge_m:
            cur.append(c)
        else:
            groups.append(cur)
            cur = [c]
    groups.append(cur)
    return [float(np.mean(g)) for g in groups]


def seam_evidence(ids: npt.NDArray[Any], t: npt.NDArray[Any], s: FloatArray, d: FloatArray, bin_m: float = 25.0,
                  edge_m: float = 50.0) -> dict[str, npt.NDArray[Any]]:  # fmt: skip  # Any: ids and times of any dtype
    """Count per ``bin_m`` bin the track starts/ends and the lateral jumps (> 0.3 m per sample).

    Args:
        ids: Vehicle ID per sample.
        t: Time per sample, in seconds [s] or as timestamps; only its order within a vehicle is used.
        s: Longitudinal position per sample [m].
        d: Lateral position per sample [m].
        bin_m: Bin length [m].
        edge_m: Bins whose centre is within this distance [m] of the observed ends are not interior.

    Returns:
        A dict of per-bin arrays: ``centre`` [m], ``interior`` (bool), ``ends`` (first and last samples of tracks)
        and ``jumps``.
    """
    order = np.lexsort((t, ids))
    ids, s, d = ids[order], s[order], d[order]
    first = np.r_[True, ids[1:] != ids[:-1]]
    last = np.r_[ids[1:] != ids[:-1], True]
    lo, hi = np.nanmin(s), np.nanmax(s)
    edges = np.arange((lo // bin_m) * bin_m, hi + bin_m, bin_m)
    centre = (edges[:-1] + edges[1:]) / 2
    interior = (centre > lo + edge_m) & (centre < hi - edge_m)
    ends = np.histogram(s[first | last], bins=edges)[0]
    jump = np.r_[False, (np.abs(np.diff(d)) > 0.3) & ~first[1:]]
    jumps = np.histogram(s[jump], bins=edges)[0]
    return {"centre": centre, "interior": interior, "ends": ends, "jumps": jumps}


def seam_boundaries(
    evidence: Mapping[str, npt.NDArray[Any]], min_events: int = 5, factor: float = 5.0, merge_m: float = 75.0
) -> list[float]:
    """Return the seam positions from the tracking evidence (cluster centres of the seam bins).

    Args:
        evidence: Output of ``seam_evidence``.
        min_events: Minimum count of a seam bin (ends or jumps).
        factor: A seam bin has more than ``factor`` times the median count of the interior bins (at least 0.5).
        merge_m: Seam bins at most this far apart [m] form one seam.

    Returns:
        Seam positions ``s`` [m], increasing.
    """
    c, inner = evidence["centre"], evidence["interior"]
    cand = np.zeros(len(c), dtype=bool)
    for key in ("ends", "jumps"):
        x = evidence[key]
        med = float(np.median(x[inner])) if inner.any() else 0.0
        cand |= inner & (x >= min_events) & (x > factor * max(med, 0.5))
    return _clusters(c[cand], merge_m)


def hgv_band_profile(s: FloatArray, d: FloatArray, is_car: npt.NDArray[np.bool_], is_hgv: npt.NDArray[np.bool_],
                     n_lanes: int, bin_m: float = 50.0, min_cars: int = 30, min_hgv: int = 20,
                     priors: Mapping[str, Any] | None = None) -> dict[str, npt.NDArray[Any]]:  # fmt: skip
    """Return per bin the car lane geometry and the main peak of the HGV lateral positions.

    The car lane-1 centre ``mu`` and the spacing ``dmu`` come from a restricted GMM of the cars
    (``fit_restricted_gmm``); the peak ``p`` is the maximum of the HGV positions relative to ``mu`` in a 0.1 m
    histogram smoothed with a Gaussian of 0.2 m.

    Args:
        s: Longitudinal position per sample [m].
        d: Lateral position per sample [m].
        is_car: Per sample: car.
        is_hgv: Per sample: HGV.
        n_lanes: Number of main lanes.
        bin_m: Bin length [m].
        min_cars: Minimum number of car samples per bin for ``mu`` and ``dmu``.
        min_hgv: Minimum number of HGV samples per bin for ``peak``.
        priors: Priors of ``fit_restricted_gmm``; None uses its defaults.

    Returns:
        A dict of per-bin arrays: ``edges`` (n + 1 bin edges [m]), ``centre`` [m], ``mu`` [m], ``dmu`` [m],
        ``peak`` [m] (NaN where the bin has too few vehicles) and ``n_hgv``.
    """
    priors = priors or {}
    lo, hi = np.nanmin(s), np.nanmax(s)
    edges = np.arange((lo // bin_m) * bin_m, hi + bin_m, bin_m)
    n = len(edges) - 1
    mu, dmu, peak, nh = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=int)
    b = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n - 1)
    for i in range(n):
        m = b == i
        yc, yh = d[m & is_car], d[m & is_hgv]
        nh[i] = len(yh)
        if len(yc) < min_cars:
            continue
        f = fit_restricted_gmm(yc, n_lanes, **priors)
        mu[i], dmu[i] = f["mu"], f["dmu"]
        if len(yh) < min_hgv:
            continue
        r = yh - f["mu"]
        h, e = np.histogram(r, bins=np.arange(-0.5 * f["dmu"], (n_lanes - 0.5) * f["dmu"] + 0.1, 0.1))
        k = np.exp(-0.5 * (np.arange(-5, 6) * 0.1 / 0.2) ** 2)
        hs = np.convolve(h, k / k.sum(), mode="same")
        peak[i] = float((e[:-1] + e[1:])[np.argmax(hs)] / 2)
    return {"edges": edges, "centre": (edges[:-1] + edges[1:]) / 2, "mu": mu, "dmu": dmu, "peak": peak, "n_hgv": nh}


def unwrap_band(profile: Mapping[str, npt.NDArray[Any]], n_lanes: int) -> FloatArray:
    """Return the HGV offset per bin [m], unwrapped along ``s``.

    Of the readings ``peak - j * dmu`` (HGVs in lane j + 1) the one nearest to the previous valid bin is taken;
    the first valid bin takes lane 1 (keep right).

    Args:
        profile: Output of ``hgv_band_profile``.
        n_lanes: Number of main lanes.

    Returns:
        Offset of the HGV band relative to the lane-1 centre per bin [m]; NaN where the peak is unknown.
    """
    p, dmu = profile["peak"], profile["dmu"]
    out = np.full(len(p), np.nan)
    prev = None
    for i in range(len(p)):
        if not np.isfinite(p[i]):
            continue
        cands = p[i] - np.arange(n_lanes) * dmu[i]
        out[i] = cands[0] if prev is None else cands[np.argmin(np.abs(cands - prev))]
        prev = out[i]
    return out


def _segment(x: FloatArray, lo: int, hi: int, min_len: int, min_jump: float, out: list[int]) -> None:
    """Append the change points of ``x[lo:hi]`` to ``out`` by recursive binary segmentation.

    The split maximises ``|mean(a) - mean(b)| * sqrt(n_a n_b / (n_a + n_b))`` over pieces of at least ``min_len``
    finite values with a mean jump of at least ``min_jump``.
    """
    seg = x[lo:hi]
    ok = np.isfinite(seg)
    if ok.sum() < 2 * min_len:
        return
    best, best_k = 0.0, None
    for k in range(lo + min_len, hi - min_len + 1):
        a, b = x[lo:k], x[k:hi]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < min_len or len(b) < min_len:
            continue
        jump = abs(np.mean(a) - np.mean(b))  # least-squares split (medians jump to the majority of a mixed piece)
        score = jump * np.sqrt(len(a) * len(b) / (len(a) + len(b)))
        if jump >= min_jump and score > best:
            best, best_k = score, k
    if best_k is None:
        return
    out.append(best_k)
    _segment(x, lo, best_k, min_len, min_jump, out)
    _segment(x, best_k, hi, min_len, min_jump, out)


def band_boundaries(
    profile: Mapping[str, npt.NDArray[Any]], offsets: FloatArray, min_segment_m: float = 150.0, min_jump_m: float = 0.6
) -> list[float]:
    """Return the change points of the unwrapped HGV offset (binary segmentation, least squares).

    Neighbouring pieces whose median levels differ by less than ``min_jump_m`` are merged afterwards.

    Args:
        profile: Output of ``hgv_band_profile`` (``edges``).
        offsets: Unwrapped offset per bin [m] (``unwrap_band``).
        min_segment_m: Minimum length of a piece [m] (at least two bins).
        min_jump_m: Minimum jump between neighbouring pieces [m].

    Returns:
        View boundaries ``s`` [m] (bin edges), increasing.
    """
    bin_m = float(np.median(np.diff(profile["edges"])))
    cuts: list[int] = []
    _segment(offsets, 0, len(offsets), max(2, int(round(min_segment_m / bin_m))), min_jump_m, cuts)
    cuts = sorted(cuts)
    # merge neighbouring pieces whose levels differ by less than min_jump_m (over-segmentation)
    while cuts:
        bounds = [0, *cuts, len(offsets)]
        lev = [
            np.nanmedian(offsets[a:b]) if np.isfinite(offsets[a:b]).any() else np.nan
            for a, b in zip(bounds[:-1], bounds[1:])
        ]
        jumps = [
            abs(lev[k + 1] - lev[k]) if np.isfinite(lev[k]) and np.isfinite(lev[k + 1]) else 0.0
            for k in range(len(cuts))
        ]
        k = int(np.argmin(jumps))
        if jumps[k] >= min_jump_m:
            break
        cuts.pop(k)
    return [float(profile["edges"][k]) for k in cuts]


def view_index(s: npt.ArrayLike, boundaries: Sequence[float]) -> npt.NDArray[np.intp]:
    """Return the camera view of each position: the number of view boundaries at or before it.

    Args:
        s: Longitudinal positions [m].
        boundaries: View boundaries [m], increasing (e.g. from ``band_boundaries``).

    Returns:
        View index per position (0 before the first boundary).
    """
    return np.searchsorted(np.asarray(boundaries, dtype=float), s, side="right")


def view_shift(s: FloatArray, boundaries: Sequence[float], deltas: npt.ArrayLike, blend_m: float = 25.0) -> FloatArray:
    """Return the per-row offset: ``deltas[v]`` inside view ``v``, blended linearly around each boundary.

    Args:
        s: Longitudinal positions [m].
        boundaries: View boundaries [m], increasing.
        deltas: Offset per view [m] (``len(boundaries) + 1`` values).
        blend_m: Half-width [m] of the linear blend around each boundary.

    Returns:
        Offset per position [m].
    """
    deltas = np.asarray(deltas, dtype=float)
    if not len(boundaries):
        return np.full(len(s), deltas[0])
    xs, ys = [], []
    for k, b in enumerate(boundaries):
        xs += [b - blend_m, b + blend_m]
        ys += [deltas[k], deltas[k + 1]]
    return np.interp(s, xs, ys, left=deltas[0], right=deltas[-1])
