# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``resampling``: the common output grid (before Step 6)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ResamplingConfig:
    """Resampling onto the common output grid (before Step 6).

    Columns the pipeline does not know are interpolated linearly if they
    are floating point and otherwise take the nearest native sample; the
    three lists override that per column.

    Attributes:
        rate_hz: Rate of the grid ``t0 + k / rate_hz`` in Hz; ``None`` keeps the native rate. Defaults to 10.0 Hz.
        interpolate_columns: Columns always interpolated linearly in time (must be numeric). Defaults to [].
        nearest_columns: Columns always taken from the nearest native sample. Defaults to [].
        drop_columns: Columns left out of the output. Defaults to [].
    """

    rate_hz: float | None = 10.0
    interpolate_columns: list[str] = field(default_factory=list)
    nearest_columns: list[str] = field(default_factory=list)
    drop_columns: list[str] = field(default_factory=list)
