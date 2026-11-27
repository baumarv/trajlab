# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``alignment``: Step 2, the road-edge alignment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AlignmentConfig:
    """Step 2: road-edge alignment.

    Attributes:
        enabled: Run the step. Defaults to True.
        km_step: Longitudinal bin width of the road-edge profile in meters. Defaults to 10.0 m.
        smoothing_sigma_m: Gaussian smoothing sigma of the profile in meters. Defaults to 30.0 m.
        quantile: Quantile (0-1) of ``pos_lat`` per bin that defines the right road edge. Defaults to 0.05.
        target_offset_m: Lateral position in meters the road-edge profile is moved to (center of lane 1). Defaults to
            2.0 m.
        edge_freeze_m: Length in meters at each end of the profile frozen to the first interior value; 0 disables the
            freeze. Defaults to 0.0 m (no freeze; a 100 m freeze leaves the reference-line deviation at the ends
            uncorrected and raises the lane-change density there).
        edge_freeze_bins: Legacy setting in bins; overrides ``edge_freeze_m`` if set. Defaults to None.
        profile_classes: Classes whose positions define the road-edge profile (e.g. ``["Car"]``: not displaced by
            perspective); the profile is applied to all rows. Defaults to None (all rows).
    """

    enabled: bool = True
    km_step: float = 10.0
    smoothing_sigma_m: float = 30.0
    quantile: float = 0.05
    target_offset_m: float = 2.0
    edge_freeze_m: float = 0.0
    edge_freeze_bins: int | None = None
    profile_classes: list[str] | None = None
