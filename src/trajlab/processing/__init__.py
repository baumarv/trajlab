# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Processing steps of the pipeline, from raw positions to road-referenced trajectories with lanes and surroundings.

Every step has an entry function that takes a DataFrame and keyword parameters, without the configuration (e.g.
``project_to_reference_line``, ``assign_lanes``); ``processing.pipeline`` calls them in order. The names below are
re-exported for callers; the subpackages hold the implementations. Conventions: ``pos_lon`` [m] runs along the
travel direction, ``pos_lat`` [m] is positive to the left; lane 0 is the auxiliary or ramp lane, 1 the rightmost
main lane, -1 not assigned.
"""

from trajlab.processing.reference_line.projection import (
    project_onto_centerline,  # noqa: F401
    project_to_reference_line,  # noqa: F401
    check_pos_lon_increasing,  # noqa: F401
)
from trajlab.processing.perspective.hgv_offsets import (  # noqa: F401
    PerspectiveParams,
    PerspectiveResult,
    correct_perspective,
)
from trajlab.processing.alignment.road_edge import (  # noqa: F401
    AlignmentParams,
    AlignmentResult,
    align_lateral_positions,
    align_to_lower_bound,
)
from trajlab.processing.kinematics.savgol import apply_kinematic_smoothing  # noqa: F401
from trajlab.processing.kinematics.track_reconstruction import (  # noqa: F401
    KinematicsParams,
    KinematicsResult,
    reconstruct_kinematics,
)
from trajlab.processing.lanes.assignment import (  # noqa: F401
    HmmLaneParams,
    LaneAssignmentParams,
    LaneAssignmentResult,
    assign_lanes,
)
from trajlab.processing.lanes.geometry_estimation import (  # noqa: F401
    LaneGeometryParams,
    LaneGeometryResult,
    estimate_lane_geometry,
)
from trajlab.processing.lanes.geometry import (  # noqa: F401
    estimate_lanes_rolling_tracker,
    collapse_and_standardize_lanes,
)
from trajlab.processing.lanes.correction import (
    apply_lane_correction,  # noqa: F401
    resolve_in_lane_conflicts,  # noqa: F401
    detect_lane_changes,  # noqa: F401
    sewma_filter,  # noqa: F401
    estimate_lane_axis_sign,  # noqa: F401
)
from trajlab.processing.lane_changes import LaneChangeParams  # noqa: F401
from trajlab.processing.events import add_event_neighbors  # noqa: F401
from trajlab.analysis.interactions.surroundings import compute_surroundings  # noqa: F401
from trajlab.processing.surroundings.resampling import (  # noqa: F401
    ResamplingResult,
    resample_to_output_grid,
    resample_tracks,
)
from trajlab.processing.kinematics.platoon import PlatoonResult, enforce_platoon_consistency  # noqa: F401
from trajlab.processing.stitching.cascade import (
    PAPER_STAGES,  # noqa: F401
    StitchingResult,  # noqa: F401
    stitch_fragments,  # noqa: F401
    bridge_joints,  # noqa: F401
    cascaded_stitching,  # noqa: F401
    impute_trajectories,  # noqa: F401
    overlap_stages,  # noqa: F401
    stitch_trajectories,  # noqa: F401
)

# imported after the step functions above, which the pipeline module imports from this package
from trajlab.processing.pipeline import PipelineResult  # noqa: E402
from trajlab.processing import _legacy_paths  # noqa: E402

_legacy_paths.install()  # old module paths (alignment.*, reconstruction.*, _steps.*) for code that predates the move

calculate_surroundings = compute_surroundings  # alias for code that predates the rename; not public
extract_all_lane_changes = detect_lane_changes  # alias for code that predates the rename; not public
extract_lanes_rolling_tracker = estimate_lanes_rolling_tracker  # alias for code that predates the rename; not public
infer_lane_axis_sign = estimate_lane_axis_sign  # alias for code that predates the rename; not public

__all__ = [
    "AlignmentParams",
    "AlignmentResult",
    "HmmLaneParams",
    "KinematicsParams",
    "KinematicsResult",
    "LaneAssignmentParams",
    "LaneAssignmentResult",
    "LaneChangeParams",
    "LaneGeometryParams",
    "LaneGeometryResult",
    "PAPER_STAGES",
    "PerspectiveParams",
    "PerspectiveResult",
    "PipelineResult",
    "PlatoonResult",
    "ResamplingResult",
    "StitchingResult",
    "add_event_neighbors",
    "align_lateral_positions",
    "align_to_lower_bound",
    "apply_kinematic_smoothing",
    "apply_lane_correction",
    "assign_lanes",
    "bridge_joints",
    "cascaded_stitching",
    "check_pos_lon_increasing",
    "collapse_and_standardize_lanes",
    "compute_surroundings",
    "correct_perspective",
    "detect_lane_changes",
    "estimate_lane_axis_sign",
    "estimate_lane_geometry",
    "enforce_platoon_consistency",
    "estimate_lanes_rolling_tracker",
    "impute_trajectories",
    "overlap_stages",
    "project_onto_centerline",
    "project_to_reference_line",
    "reconstruct_kinematics",
    "resample_to_output_grid",
    "resample_tracks",
    "resolve_in_lane_conflicts",
    "sewma_filter",
    "stitch_fragments",
    "stitch_trajectories",
]
