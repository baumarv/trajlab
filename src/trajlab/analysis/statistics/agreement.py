# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Agreement of model and observation: Lin's concordance correlation coefficient (CCC)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def ccc(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Lin's concordance correlation coefficient of two paired samples.

    ``ccc = 2 cov(x, y) / (var(x) + var(y) + (mean(x) - mean(y))^2)`` with population moments (``ddof = 0``).

    Args:
        x: First sample, e.g. the observed values (any unit, the same as ``y``).
        y: Second sample, paired with ``x`` element by element.

    Returns:
        The CCC in [-1, 1]; 1 means perfect agreement. NaN if both samples are constant and equal.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)  # type: ignore[assignment]  # array view of the input
    mx, my = np.mean(x), np.mean(y)
    return float(2 * np.mean((x - mx) * (y - my)) / (np.var(x) + np.var(y) + (mx - my) ** 2))  # type: ignore[operator]  # x, y are arrays here
