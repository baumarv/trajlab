# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 07, lane-change detection from the smoothed lateral speed (``docs/pipeline/07_lane_change_detection.md``).

Entry function: ``detect_lane_changes`` (returns the event table). Modules in run order: ``lateral_speed`` (median
filter and SEWMA of the lateral speed), ``maneuvers`` (thresholds, intervals, event attributes). The former module
``lane_changes.detector`` is this package.
"""

from trajlab.processing.lane_changes.lateral_speed import (
    SEWMA_WIDTH_DEFAULT_SEC,
    _odd_samples,  # noqa: F401 - the former module lane_changes.detector
    sewma_alpha,
    sewma_filter,
    sewma_width_from_alpha,
    smooth_lateral_speed,
)
from trajlab.processing.lane_changes.maneuvers import (
    LaneChangeParams,
    _find_maneuver_boundaries_worker,  # noqa: F401 - the former module lane_changes.detector
    detect_lane_changes,
)

extract_all_lane_changes = detect_lane_changes  # alias for code that predates the rename; not public

__all__ = [
    "LaneChangeParams",
    "SEWMA_WIDTH_DEFAULT_SEC",
    "detect_lane_changes",
    "sewma_alpha",
    "sewma_filter",
    "sewma_width_from_alpha",
    "smooth_lateral_speed",
]
