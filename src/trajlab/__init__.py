# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Post-processing of drone-based vehicle trajectories.

The package turns raw trajectories (positions per vehicle and frame) into road-referenced, cleaned and
lane-assigned trajectories: projection onto a reference line, perspective correction of tall vehicles,
alignment, stitching, kinematic reconstruction, lane geometry and lane assignment, lane-change detection
and surrounding vehicles. The orchestrator is :func:`run_pipeline`; the steps live in
:mod:`trajlab.processing`. The run metadata of an output is read with :func:`trajlab.metadata.run_metadata`.

Example:
    >>> import trajlab
    >>> raw = trajlab.examples.synthetic_motorway()
    >>> ref_east, ref_west = trajlab.estimate_ref_lines(raw)
    >>> out = trajlab.run_pipeline(raw[raw["orientation"] > 0], ref_east, trajlab.load_preset("drone_hgv_paper"))

Attributes:
    __version__: Installed version of the package (``"2.0.0"`` when run from a source tree).
"""

from __future__ import annotations

# ruff: noqa: F401 - the package namespace re-exports the public API

from importlib.metadata import PackageNotFoundError, version

from trajlab import config, conventions, examples, io, metadata, processing, reconstruction_params, road_layout
from trajlab.io import readers as readers
from trajlab.config import (
    AlignmentConfig,
    AuxLaneZone,
    ImputationConfig,
    KinematicsConfig,
    LaneChangeConfig,
    LaneCountZone,
    LanesConfig,
    MontaninoPunzoConfig,
    PerspectiveConfig,
    PipelineConfig,
    ProjectionConfig,
    ResamplingConfig,
    StitchingConfig,
    SurroundingsConfig,
)
from trajlab.processing.pipeline import (
    PIPELINE_STEPS,
    PipelineContext,
    PipelineResult,
    PipelineStep,
    run_pipeline,
    run_pipeline_detailed,
)
from trajlab.config.loader import list_presets, load_preset, preset_dict, site_config_from_attrs
from trajlab.metadata import run_metadata
from trajlab.road_layout import LaneLayout
from trajlab.processing import (
    align_to_lower_bound,
    apply_kinematic_smoothing,
    apply_lane_correction,
    compute_surroundings,
    cascaded_stitching,
    check_pos_lon_increasing,
    collapse_and_standardize_lanes,
    detect_lane_changes,
    estimate_lanes_rolling_tracker,
    impute_trajectories,
    estimate_lane_axis_sign,
    project_onto_centerline,
    resample_to_output_grid,
    resolve_in_lane_conflicts,
    sewma_filter,
    stitch_trajectories,
)
from trajlab.io.readers import DATASETS, read_dataset
from trajlab.config.schema import config_schema, validate_config
from trajlab.processing.reference_line.reference_line import estimate_ref_lines as estimate_ref_lines

calculate_surroundings = compute_surroundings  # alias for code that predates the rename; not public
extract_all_lane_changes = detect_lane_changes  # alias for code that predates the rename; not public
extract_lanes_rolling_tracker = estimate_lanes_rolling_tracker  # alias for code that predates the rename; not public
extract_ref_lines = estimate_ref_lines  # alias for code that predates the rename; not public
infer_lane_axis_sign = estimate_lane_axis_sign  # alias for code that predates the rename; not public

__all__ = [
    "AlignmentConfig",
    "AuxLaneZone",
    "DATASETS",
    "ImputationConfig",
    "KinematicsConfig",
    "LaneChangeConfig",
    "LaneCountZone",
    "LaneLayout",
    "LanesConfig",
    "MontaninoPunzoConfig",
    "PIPELINE_STEPS",
    "PackageNotFoundError",
    "PerspectiveConfig",
    "PipelineConfig",
    "PipelineContext",
    "PipelineResult",
    "PipelineStep",
    "ProjectionConfig",
    "ResamplingConfig",
    "StitchingConfig",
    "SurroundingsConfig",
    "align_to_lower_bound",
    "annotations",
    "apply_kinematic_smoothing",
    "apply_lane_correction",
    "cascaded_stitching",
    "check_pos_lon_increasing",
    "collapse_and_standardize_lanes",
    "compute_surroundings",
    "config_schema",
    "detect_lane_changes",
    "estimate_lane_axis_sign",
    "estimate_lanes_rolling_tracker",
    "estimate_ref_lines",
    "impute_trajectories",
    "list_presets",
    "load_preset",
    "preset_dict",
    "project_onto_centerline",
    "read_dataset",
    "resample_to_output_grid",
    "resolve_in_lane_conflicts",
    "run_metadata",
    "run_pipeline",
    "run_pipeline_detailed",
    "sewma_filter",
    "site_config_from_attrs",
    "stitch_trajectories",
    "validate_config",
    "version",
]

try:
    __version__ = version("trajlab")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "2.0.0"
