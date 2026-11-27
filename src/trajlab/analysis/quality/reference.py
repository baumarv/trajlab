# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reference bands and acceptance tests for reconstruction quality (fixed before the evaluation).

* The reference is pooled from accepted datasets (highD and exiD) per speed band ``SPEED_BANDS``; a band with fewer
  than ``min_n`` reference values is merged with its neighbour (``band_edges``).
* ``exceedance_test``: share of candidate values above the reference band's p95. A dataset matching the reference has
  5 % by construction; it passes if the share is at most ``limit`` (10 %) plus the one-sided 95 % sampling margin
  1.645 sqrt(limit (1 - limit) / n).
* ``ratio_test``: candidate median against ``factor`` times the reference median (position residual).
* ``envelope_test``: a statistic of the candidate (median strongest braking, share below -1 m/s^2 in steady following)
  lies within the range spanned by the reference datasets, widened by a tolerance. Used where the accepted datasets
  themselves differ (highD brakes more in steady following than exiD), so that matching either one passes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

#: Speed bands [m/s] of the reference.
SPEED_BANDS = (0.0, 10.0, 20.0, 30.0, np.inf)


def band_labels(edges: Sequence[float]) -> list[str]:
    """Label speed bands by their edges.

    Args:
        edges: Band edges [m/s], increasing; the last may be ``inf``.

    Returns:
        One label per band, e.g. ``"0-10"``, ..., ``">=30"`` for an open upper band.
    """
    return [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(edges[:-1], edges[1:])]


def band_edges(
    ref_speed: npt.ArrayLike, edges: Sequence[float] = SPEED_BANDS, min_n: int = 50
) -> tuple[tuple[float, ...], list[str]]:
    """Merge every speed band with too few reference values into its neighbour.

    A band is merged with the next faster band; the fastest band with the slower one.

    Args:
        ref_speed: Speeds of the reference values [m/s].
        edges: Initial band edges [m/s].
        min_n: Minimum number of reference values per band.

    Returns:
        The remaining edges [m/s] and the labels of the bands that were merged away (labels at the time of
        merging).
    """
    e = list(edges)
    v = np.asarray(ref_speed, dtype=float)
    merged = []
    changed = True
    while changed and len(e) > 2:
        changed = False
        counts = np.histogram(v, bins=e)[0]
        for i, c in enumerate(counts):
            if c < min_n:
                j = i + 1 if i + 1 < len(counts) else i  # remove the edge to the right (or left for the last band)
                merged.append(band_labels(e)[i])
                del e[j]
                changed = True
                break
    return tuple(e), merged


def assign_band(v: npt.ArrayLike, edges: Sequence[float]) -> npt.NDArray[np.object_]:
    """Assign every speed to its speed band.

    Args:
        v: Speeds [m/s].
        edges: Band edges [m/s] (e.g. from ``band_edges``).

    Returns:
        The band label (``band_labels``) per speed; speeds outside the edges go to the outer bands.
    """
    labels = band_labels(edges)
    i = np.clip(np.searchsorted(np.asarray(edges[1:-1]), np.asarray(v, dtype=float), side="right"), 0, len(labels) - 1)
    return np.asarray(labels, dtype=object)[i]


def exceedance_test(
    values: npt.ArrayLike, ref_values: npt.ArrayLike, limit: float = 0.10, q: float = 0.95
) -> dict[str, Any]:  # Any: count, floats and the verdict (bool or None)
    """Test the share of candidate values above a reference quantile.

    Args:
        values: Candidate values; non-finite values are dropped.
        ref_values: Reference values; non-finite values are dropped.
        limit: Admissible share above the quantile [-], 0 … 1.
        q: Reference quantile [-], 0 … 1.

    Returns:
        ``n``, ``ref_q`` (the reference quantile, unit of the values), ``share`` [-], ``bound``
        (``limit + 1.645 SE(limit)``) and ``pass`` (``share <= bound``; None without values).
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    r = np.asarray(ref_values, dtype=float)
    r = r[np.isfinite(r)]
    if not len(v) or not len(r):
        return {"n": len(v), "ref_q": np.nan, "share": np.nan, "bound": np.nan, "pass": None}
    thr = float(np.quantile(r, q))
    share = float(np.mean(v > thr))
    bound = limit + 1.645 * np.sqrt(limit * (1 - limit) / len(v))
    return {"n": len(v), "ref_q": thr, "share": share, "bound": float(bound), "pass": bool(share <= bound)}


def ratio_test(
    values: npt.ArrayLike, ref_values: npt.ArrayLike, factor: float = 1.5
) -> dict[str, Any]:  # Any: count, floats and the verdict (bool or None)
    """Test the candidate median against a multiple of the reference median.

    Args:
        values: Candidate values; non-finite values are dropped.
        ref_values: Reference values; non-finite values are dropped.
        factor: Admissible ratio of the medians [-].

    Returns:
        ``n``, ``median``, ``ref_median``, ``ratio`` and ``pass`` (``median <= factor * ref_median``; None without
        values).
    """
    v, r = np.asarray(values, dtype=float), np.asarray(ref_values, dtype=float)
    v, r = v[np.isfinite(v)], r[np.isfinite(r)]
    if not len(v) or not len(r):
        return {"n": len(v), "median": np.nan, "ref_median": np.nan, "ratio": np.nan, "pass": None}
    mv, mr = float(np.median(v)), float(np.median(r))
    return {
        "n": len(v),
        "median": mv,
        "ref_median": mr,
        "ratio": mv / mr if mr > 0 else np.nan,
        "pass": bool(mv <= factor * mr),
    }


def envelope_test(
    value: float, ref_values: Mapping[str, float], tol: float
) -> dict[str, Any]:  # Any: floats and the verdict (bool or None)
    """Test whether a candidate statistic lies within the range spanned by the reference datasets.

    Args:
        value: The candidate's statistic.
        ref_values: Reference dataset name -> its statistic; non-finite values are ignored.
        tol: Widening of the range on both sides, in the unit of the statistic (e.g. [m/s^2] for the median
            strongest braking, [-] for a share).

    Returns:
        ``value``, ``low`` and ``high`` (``min(ref) - tol`` and ``max(ref) + tol``) and ``pass`` (None without a
        finite value).
    """
    r = [x for x in ref_values.values() if np.isfinite(x)]
    if not r or not np.isfinite(value):
        return {"value": value, "low": np.nan, "high": np.nan, "pass": None}
    lo, hi = min(r) - tol, max(r) + tol
    return {"value": float(value), "low": float(lo), "high": float(hi), "pass": bool(lo <= value <= hi)}


def steady_statistics(windows: pd.DataFrame) -> dict[str, float]:
    """Summarise steady-following windows.

    Args:
        windows: Result of ``steady.steady_windows`` (columns listed there).

    Returns:
        ``n``, ``a_min_median`` (median strongest acceleration [m/s^2]), ``below_m1`` (share of windows below
        -1 m/s^2 [-], 0 … 1) and ``jerk_p95`` (median p95 |jerk| [m/s^3]).
    """
    if windows.empty:
        return {"n": 0, "a_min_median": np.nan, "below_m1": np.nan, "jerk_p95": np.nan}
    return {
        "n": len(windows),
        "a_min_median": float(windows["a_min"].median()),
        "below_m1": float((windows["a_min"] < -1).mean()),
        "jerk_p95": float(windows["jerk_p95"].median()),
    }
