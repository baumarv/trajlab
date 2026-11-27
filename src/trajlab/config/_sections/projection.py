# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``projection``: Step 1, the Frenet projection onto the reference line."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProjectionConfig:
    """Step 1: Frenet projection.

    Attributes:
        enabled: Run the step. Defaults to True.
        direction_consistency_min: Minimum share (0-1) of moving vehicles that must travel in the same direction along
            the reference line (Step 1), and in the direction of increasing ``pos_lon`` (checked again in Steps 3-6).
            Defaults to 0.9.
    """

    enabled: bool = True
    direction_consistency_min: float = 0.9
