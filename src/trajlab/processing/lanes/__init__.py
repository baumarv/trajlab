# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Steps 06, 08 and 09, lane geometry and lane assignment (pages 06, 08 and 09 of ``docs/pipeline/``).

Entry function of step 06: ``estimate_lane_geometry`` (parameters ``LaneGeometryParams``) in
``geometry_estimation``, which runs the rolling GMM tracker of ``geometry``. Entry function of steps 08 and 09:
``assign_lanes`` (parameters ``LaneAssignmentParams``) in ``assignment``; it runs the lane-change detection of step
07, then the heuristic of ``correction`` or the hidden Markov model of ``hmm``. ``geometric`` and ``lane_sources``
derive lane layouts from maps and trajectories outside the chain.
"""

from trajlab.processing.lanes.geometry_estimation import (
    LaneGeometryParams,
    LaneGeometryResult,
    estimate_lane_geometry,
)
from trajlab.processing.lanes.assignment import (
    HmmLaneParams,
    LaneAssignmentParams,
    LaneAssignmentResult,
    assign_lanes,
)

__all__ = [
    "HmmLaneParams",
    "LaneAssignmentParams",
    "LaneAssignmentResult",
    "LaneGeometryParams",
    "LaneGeometryResult",
    "assign_lanes",
    "estimate_lane_geometry",
]
