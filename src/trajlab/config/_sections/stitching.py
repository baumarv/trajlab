# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Sections ``stitching`` and ``imputation``: the optional trajectory stitching and re-gridding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class StitchingConfig:
    """Optional step: trajectory stitching.

    Attributes:
        enabled: Run the step. Defaults to False.
        stages: Parameter dicts for ``cascaded_stitching`` (keyword arguments of ``stitch_trajectories``). ``None`` uses
            the built-in 4-stage cascade; ``"overlap"`` uses ``overlap_stages()`` (multi-camera data with overlapping
            fields of view, I-24 MOTION). Defaults to None.
        bridge_joints: Join the fragments of each stitched vehicle with cubic Hermite bridges (``bridge_joints``: 0.5 s
            trimmed at both fragment ends, C1 joint). Needed when fragments overlap in time. Defaults to False.
        bridge_trim_sec: Seconds trimmed at both fragment ends of a joint. Defaults to 0.5 s.
    """

    enabled: bool = False
    stages: list[dict[str, Any]] | str | None = None
    bridge_joints: bool = False
    bridge_trim_sec: float = 0.5


@dataclass
class ImputationConfig:
    """Optional step: imputation (re-gridding each track).

    Attributes:
        enabled: Run the step. Defaults to False.
        fps: Frame rate of the imputation grid in Hz. Defaults to 30.
        max_gap_sec: Longest gap in seconds that is filled; longer gaps stay gaps. Defaults to 3.0 s.
    """

    enabled: bool = False
    fps: int = 30
    max_gap_sec: float = 3.0
