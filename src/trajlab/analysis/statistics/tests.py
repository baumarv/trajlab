# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Paired tests and multiple-testing correction: exact McNemar test and Holm adjustment."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest

from trajlab.typing import FloatArray


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> tuple[int, int, float]:
    """Run the exact McNemar test of two paired binary verdicts.

    The discordant pairs are tested against a binomial distribution with p = 0.5.

    Args:
        a: Verdicts (bool) of the first method, one per case.
        b: Verdicts (bool) of the second method for the same cases.

    Returns:
        ``(n10, n01, p)``: the number of pairs with ``a`` true and ``b`` false, the number with ``a`` false and ``b``
        true, and the two-sided exact binomial p value (1.0 without discordant pairs).
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)  # type: ignore[assignment]  # array view of the input
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))  # type: ignore[operator]  # a, b are bool arrays here
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n10, n01, float(p)


def holm(p: Sequence[float]) -> FloatArray:
    """Adjust p values for multiple testing with the Holm step-down method.

    Args:
        p: Unadjusted p values.

    Returns:
        Holm-adjusted p values in the order of ``p``, capped at 1.
    """
    p = np.asarray(p, dtype=float)  # type: ignore[assignment]  # array view of the input
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj
