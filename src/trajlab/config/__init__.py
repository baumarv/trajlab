# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Configuration of the pipeline: the nested ``PipelineConfig``, its schema, presets, site and dataset files.

* ``pipeline``: ``PipelineConfig`` and the flat aliases; it re-exports the section dataclasses, which are defined one
  module per processing step in the private ``_sections`` package.
* ``schema``: schema and validation derived from the dataclasses.
* ``loader``: presets (``presets/*.yaml``), site files (``sites/*.yaml``) and dataset files (``datasets/*.yaml``),
  shipped as package data.
"""

from __future__ import annotations

from trajlab.config.loader import (
    list_datasets,
    load_dataset,
    speed_limit_mps,
    list_presets,
    list_sites,
    load_preset,
    load_site,
    preset_dict,
    site_config_from_attrs,
    site_pipeline_config,
)
from trajlab.config.pipeline import (
    AUX_LANE_ZONE_KINDS,
    AlignmentConfig,
    AuxLaneZone,
    EXTERNALLY_USED_FLAT_NAMES,
    FLAT_ALIASES,
    GMM_MODELS,
    HmmConfig,
    ImputationConfig,
    JOINT_OFFSET_SCOPES,
    KINEMATICS_METHODS,
    KinematicsConfig,
    LANE_ASSIGNMENT_METHODS,
    LaneChangeConfig,
    LaneCountZone,
    LanesConfig,
    MontaninoPunzoConfig,
    PERSPECTIVE_CORRECTIONS,
    PerspectiveConfig,
    PipelineConfig,
    ProjectionConfig,
    ResamplingConfig,
    SECTIONS,
    SECTION_FIELDS,
    StitchingConfig,
    SurroundingsConfig,
    VIEW_DETECTIONS,
    lanes_at,
)

__all__ = [
    "AUX_LANE_ZONE_KINDS",
    "AlignmentConfig",
    "AuxLaneZone",
    "EXTERNALLY_USED_FLAT_NAMES",
    "FLAT_ALIASES",
    "GMM_MODELS",
    "HmmConfig",
    "ImputationConfig",
    "JOINT_OFFSET_SCOPES",
    "KINEMATICS_METHODS",
    "KinematicsConfig",
    "LANE_ASSIGNMENT_METHODS",
    "LaneChangeConfig",
    "LaneCountZone",
    "LanesConfig",
    "MontaninoPunzoConfig",
    "PERSPECTIVE_CORRECTIONS",
    "PerspectiveConfig",
    "PipelineConfig",
    "ProjectionConfig",
    "ResamplingConfig",
    "SECTIONS",
    "SECTION_FIELDS",
    "StitchingConfig",
    "SurroundingsConfig",
    "VIEW_DETECTIONS",
    "lanes_at",
    "list_datasets",
    "list_presets",
    "load_dataset",
    "speed_limit_mps",
    "list_sites",
    "load_preset",
    "load_site",
    "preset_dict",
    "site_config_from_attrs",
    "site_pipeline_config",
]
