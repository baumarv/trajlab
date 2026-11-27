# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Bootstrap confidence intervals with one generator per statistic and key-sorted inputs.

Earlier analysis scripts drew bootstrap samples from module-level generators in the order of the calls and resampled
rows in the order in which parallel jobs had finished, so an interval depended on unrelated earlier calls and on job
timing. Here every statistic gets its own generator (``generator(seed, name)``) and its input is sorted by a key
before any row is drawn: the same data give the same interval regardless of call order or row order.

Main functions: ``generator``, ``sort_by_key``, ``cluster_bootstrap`` (whole clusters, e.g. recording units, are
resampled) and ``stratified_median_ci`` (resampling within strata). Intervals are percentile intervals.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

#: Default seed of the statistics (fixed, so that the intervals are reproducible).
SEED = 20261019


def generator(seed: int, name: str) -> np.random.Generator:
    """Create the random generator of one named statistic.

    Args:
        seed: Base seed of the analysis (e.g. ``SEED``).
        name: Name of the statistic; its CRC-32 is the second seed word, so every name gets its own stream.

    Returns:
        A NumPy generator seeded with ``[seed, crc32(name)]``.
    """
    return np.random.default_rng([int(seed), zlib.crc32(name.encode("utf-8"))])


def sort_by_key(df: pd.DataFrame, key: Sequence[str]) -> pd.DataFrame:
    """Sort the rows by key columns so that the row order no longer depends on job completion.

    Args:
        df: Input table.
        key: Key columns; columns missing from ``df`` are skipped. Values are compared as strings, the sort is stable.

    Returns:
        The sorted table with a fresh ``RangeIndex``.

    Raises:
        KeyError: If none of the key columns is in ``df``.
    """
    cols = [c for c in key if c in df.columns]
    if not cols:
        raise KeyError(f"none of the key columns {list(key)} in the frame")
    order = df[cols].astype(str).apply(tuple, axis=1)
    return df.iloc[np.argsort(order.to_numpy(), kind="stable")].reset_index(drop=True)


def cluster_bootstrap(
    df: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float],
    *,
    rng: np.random.Generator,
    cluster: str = "unit",
    key: Sequence[str] = ("set", "dataset", "unit", "id"),
    n: int = 1000,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Compute the estimate and percentile interval of a statistic, resampling whole clusters.

    The frame is first sorted by ``key``; each replicate draws ``n_clusters`` clusters with replacement and evaluates
    ``stat`` on the concatenated rows. NaN replicates are ignored by the quantiles.

    Args:
        df: Input table, one row per case.
        stat: Statistic of a table, e.g. a median of a column.
        rng: Generator of this statistic (``generator(seed, name)``).
        cluster: Column with the cluster label (e.g. ``"unit"``, a recording unit).
        key: Columns that define the canonical row order (see ``sort_by_key``).
        n: Number of bootstrap replicates.
        level: Confidence level of the interval [-], 0 … 1, e.g. 0.95.

    Returns:
        ``(estimate, lower, upper)``: ``stat`` on the full (sorted) frame and the lower and upper percentile bounds.

    Raises:
        KeyError: From ``sort_by_key``, if none of the ``key`` columns is in ``df``.
    """  # noqa: DOC502
    d = sort_by_key(df, key)
    labels = d[cluster].astype(str).to_numpy()
    groups = [np.flatnonzero(labels == u) for u in np.unique(labels)]
    vals = [
        stat(d.iloc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]) for _ in range(n)
    ]
    a = (1.0 - level) / 2.0
    return float(stat(d)), float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1.0 - a))


def stratified_median_ci(
    values: Sequence[float], strata: Sequence[object], *, rng: np.random.Generator, n: int = 2000, level: float = 0.95
) -> tuple[float, float]:
    """Compute the percentile interval of the median, resampling within each stratum.

    Each replicate draws, in every stratum, as many values with replacement as the stratum has, and takes the median
    of the pooled draw.

    Args:
        values: Values (any unit; the interval has the same unit).
        strata: Stratum label per value (e.g. the dataset); compared as strings.
        rng: Generator of this statistic (``generator(seed, name)``).
        n: Number of bootstrap replicates.
        level: Confidence level of the interval [-], 0 … 1, e.g. 0.95.

    Returns:
        ``(lower, upper)`` bounds of the interval of the median.
    """
    v, s = np.asarray(values, dtype=float), np.asarray(strata).astype(str)
    groups = [np.flatnonzero(s == g) for g in np.unique(s)]
    meds = [np.median(v[np.concatenate([rng.choice(g, len(g)) for g in groups])]) for _ in range(n)]
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(meds, [a, 1.0 - a])
    return float(lo), float(hi)
