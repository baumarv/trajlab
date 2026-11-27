# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``lane_change``: Step 5, the lane-change detection and lane correction."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from trajlab import conventions as C


@dataclass
class LaneChangeConfig:
    """Step 5: lane-change detection and lane correction.

    Attributes:
        enabled: Run the step. Defaults to True.
        lat_speed_threshold_mps: Smoothed lateral speed in m/s above which a lane-change interval starts. Defaults to
            0.1 m/s.
        median_kernel_sec: Median-filter width in seconds for the lateral velocity. Defaults to 0.167 s (5 samples at 30
            Hz).
        sewma_halfwidth_sec: Half-width of the SEWMA kernel in seconds. Defaults to 0.5 s (15 samples at 30 Hz).
        sewma_width_sec: Width T of the symmetric exponential kernel (Thiemann et al. 2008) in seconds; per vehicle
            ``alpha = exp(-dt / T)``. Defaults to 0.3164 s (the former ``alpha = 0.9`` at 30 Hz).
        sewma_alpha: Deprecated per-sample decay factor; if set, it is read at 30 Hz, converted to ``sewma_width_sec``
            and a ``DeprecationWarning`` is emitted. Defaults to None.
        min_displacement_m: Minimum lateral displacement in meters of a lane change. Defaults to 1.5 m.
        edge_buffer_m: Events whose crossing lies within this distance (m) of either end of the road get ``near_road_end
            = True`` (artefacts of the section ends are concentrated there; excluded from behavioral statistics by
            default). Defaults to 30.0 m.
    """

    enabled: bool = True
    lat_speed_threshold_mps: float = 0.1
    median_kernel_sec: float = 0.167
    sewma_halfwidth_sec: float = 0.5
    sewma_width_sec: float = C.SEWMA_WIDTH_DEFAULT_SEC
    sewma_alpha: float | None = None
    min_displacement_m: float = 1.5
    edge_buffer_m: float = 30.0

    def effective_sewma_width_sec(self) -> float:
        """Return the SEWMA kernel width [s] to use.

        Returns:
            ``sewma_width_sec``, or, if the deprecated ``sewma_alpha`` is set, the width ``-(1/30) / ln(alpha)`` of
            that per-sample factor read at 30 Hz (a ``DeprecationWarning`` is emitted).
        """
        if self.sewma_alpha is None:
            return self.sewma_width_sec
        warnings.warn(
            "lane_change.sewma_alpha / lc_sewma_alpha is a per-sample factor and is read at 30 Hz; "
            "use lane_change.sewma_width_sec (seconds) instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return -(1.0 / 30.0) / float(np.log(self.sewma_alpha))
