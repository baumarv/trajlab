# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Translate a ``PipelineConfig`` into the parameters of the entry functions of the processing steps.

The steps (``project_to_reference_line``, ``align_lateral_positions``, ...) take a DataFrame and keyword parameters
or a small ``<Step>Params`` dataclass; they do not know the configuration. ``run_pipeline`` reads the configuration
once per step through the functions below, one per step, and passes the result to the entry function. This keeps the
mapping from configuration fields to step parameters in one place. Apart from ``processing.pipeline`` this is the
only module of ``trajlab.processing`` that imports ``trajlab.config``.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pandas as pd

from trajlab.config import PipelineConfig
from trajlab.processing.alignment import AlignmentParams
from trajlab.processing.kinematics import KinematicsParams
from trajlab.processing.perspective.hgv_offsets import PERSPECTIVE_FIELDS, PerspectiveParams
from trajlab.processing.lane_changes import LaneChangeParams
from trajlab.processing.lanes import HmmLaneParams, LaneAssignmentParams, LaneGeometryParams
from trajlab.road_layout import LaneLayout


def projection_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``project_to_reference_line``.

    Args:
        config: Pipeline configuration (``projection``).

    Returns:
        ``direction_consistency_min``.
    """
    return {"direction_consistency_min": config.projection.direction_consistency_min}


def lane_layout(config: PipelineConfig) -> LaneLayout:
    """Return the lane layout of the site (shared by several steps).

    Args:
        config: Pipeline configuration (``lanes.n_main_lanes``, ``lanes.auxiliary_lane_zones``,
            ``lanes.lane_count_zones``).

    Returns:
        The ``LaneLayout``.
    """
    lanes = config.lanes
    return LaneLayout(
        n_main_lanes=lanes.n_main_lanes,
        auxiliary_lane_zones=lanes.auxiliary_lane_zones,
        lane_count_zones=lanes.lane_count_zones,
    )


def alignment_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``align_lateral_positions``.

    Args:
        config: Pipeline configuration (``alignment``, the lane layout and ``lanes.gmm_prior_eta_m``).

    Returns:
        ``params``, ``layout`` and ``lane_width_m``.
    """
    a = config.alignment
    params = AlignmentParams(
        km_step=a.km_step,
        smoothing_sigma_m=a.smoothing_sigma_m,
        quantile=a.quantile,
        target_offset_m=a.target_offset_m,
        edge_freeze_m=a.edge_freeze_m,
        edge_freeze_bins=a.edge_freeze_bins,
        profile_classes=a.profile_classes,
    )
    return {"params": params, "layout": lane_layout(config), "lane_width_m": config.lanes.gmm_prior_eta_m}


def stitching_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``stitch_fragments``.

    Args:
        config: Pipeline configuration (``stitching``).

    Returns:
        ``stages`` (as configured: a list, ``"overlap"`` or None), ``bridge_joints`` and ``bridge_trim_sec``.
    """
    s = config.stitching
    return {"stages": s.stages, "bridge_joints": s.bridge_joints, "bridge_trim_sec": s.bridge_trim_sec}


def imputation_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``impute_trajectories``.

    Args:
        config: Pipeline configuration (``imputation``).

    Returns:
        ``fps`` and ``max_gap_sec``.
    """
    return {"fps": config.imputation.fps, "max_gap_sec": config.imputation.max_gap_sec}


def kinematics_params(config: PipelineConfig) -> KinematicsParams:
    """Return the parameters of ``reconstruct_kinematics``; reads the profiles of a spatial correction from file.

    Args:
        config: Pipeline configuration (``kinematics``, ``projection.direction_consistency_min``).

    Returns:
        The ``KinematicsParams``.
    """
    k = config.kinematics
    profiles = pd.read_parquet(k.spatial_correction["profiles"]) if k.spatial_correction else None
    return KinematicsParams(
        method=k.method,
        smooth_window_sec=k.smooth_window_sec,
        smooth_window_frames=k.smooth_window_frames,
        poly_order=k.poly_order,
        max_reversal_m=k.max_reversal_m,
        lateral_smooth_window_sec=k.lateral_smooth_window_sec,
        direction_consistency_min=config.projection.direction_consistency_min,
        mp=k.mp,
        reconstruction=k.reconstruction,
        spatial_correction_profiles=profiles,
    )


def lane_geometry_params(config: PipelineConfig) -> LaneGeometryParams:
    """Return the parameters of ``estimate_lane_geometry`` (the layout comes from ``lane_layout``).

    Args:
        config: Pipeline configuration (``lanes``, ``projection.direction_consistency_min``).

    Returns:
        The ``LaneGeometryParams``.
    """
    lanes = config.lanes
    return LaneGeometryParams(
        lon_step_m=lanes.lon_step_m,
        window_size_m=lanes.window_size_m,
        max_drift_m=lanes.max_drift_m,
        gmm_model=lanes.gmm_model,
        gmm_prior_eta_m=lanes.gmm_prior_eta_m,
        gmm_prior_kappa=lanes.gmm_prior_kappa,
        gmm_prior_nu=lanes.gmm_prior_nu,
        gmm_prior_varsigma2_m2=lanes.gmm_prior_varsigma2_m2,
        direction_consistency_min=config.projection.direction_consistency_min,
    )


def lane_change_params(config: PipelineConfig) -> LaneChangeParams:
    """Return the settings of the lane-change detector.

    Args:
        config: Pipeline configuration (``lane_change``; the deprecated ``sewma_alpha`` is converted with a warning).

    Returns:
        The ``LaneChangeParams``.
    """
    lc = config.lane_change
    return LaneChangeParams(
        lat_speed_threshold_mps=lc.lat_speed_threshold_mps,
        min_displacement_m=lc.min_displacement_m,
        median_kernel_sec=lc.median_kernel_sec,
        sewma_halfwidth_sec=lc.sewma_halfwidth_sec,
        sewma_width_sec=lc.effective_sewma_width_sec(),
    )


def lane_assignment_params(config: PipelineConfig) -> LaneAssignmentParams:
    """Return the parameters of ``assign_lanes`` (the layout comes from ``lane_layout``).

    Args:
        config: Pipeline configuration (``lanes``, ``lanes.hmm``, ``lane_change``,
            ``projection.direction_consistency_min``).

    Returns:
        The ``LaneAssignmentParams``.
    """
    lanes = config.lanes
    hmm = HmmLaneParams(**{f.name: getattr(lanes.hmm, f.name) for f in fields(HmmLaneParams)})
    return LaneAssignmentParams(
        method=lanes.assignment_method,
        lane_changes=lane_change_params(config),
        resolve_conflicts=lanes.resolve_conflicts,
        keep_unresolved_lane=lanes.keep_unresolved_lane,
        edge_buffer_m=config.lane_change.edge_buffer_m,
        direction_consistency_min=config.projection.direction_consistency_min,
        hmm=hmm,
    )


def event_tolerance_s(config: PipelineConfig) -> float | None:
    """Return the time tolerance of ``add_event_neighbors``.

    Args:
        config: Pipeline configuration (``resampling.rate_hz``).

    Returns:
        Half the output step [s] on a resampled grid; None (half the median sampling interval) without resampling.
    """
    rate = config.resampling.rate_hz
    return 0.5 / rate if rate else None


def resampling_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``resample_tracks`` (without the reconstruction results).

    Args:
        config: Pipeline configuration (``resampling``, ``kinematics.mp.rate_hz``).

    Returns:
        ``rate_hz``, ``interpolate_columns``, ``nearest_columns``, ``drop_columns`` and ``mp_rate_hz``.
    """
    r = config.resampling
    return {
        "rate_hz": r.rate_hz,
        "interpolate_columns": r.interpolate_columns,
        "nearest_columns": r.nearest_columns,
        "drop_columns": r.drop_columns,
        "mp_rate_hz": config.kinematics.mp.rate_hz,
    }


def surroundings_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``compute_surroundings``.

    Args:
        config: Pipeline configuration (``surroundings``).

    Returns:
        ``default_length_m`` and ``tie_tolerance_m``.
    """
    s = config.surroundings
    return {"default_length_m": s.default_vehicle_length_m, "tie_tolerance_m": s.tie_tolerance_m}


def platoon_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``enforce_platoon_consistency``.

    Args:
        config: Pipeline configuration (``kinematics.mp``, ``resampling.rate_hz``, ``surroundings``,
            ``projection.direction_consistency_min``).

    Returns:
        ``mp``, ``output_rate_hz``, ``default_vehicle_length_m``, ``tie_tolerance_m`` and
        ``direction_consistency_min``.
    """
    return {
        "mp": config.kinematics.mp,
        "output_rate_hz": config.resampling.rate_hz,
        "default_vehicle_length_m": config.surroundings.default_vehicle_length_m,
        "tie_tolerance_m": config.surroundings.tie_tolerance_m,
        "direction_consistency_min": config.projection.direction_consistency_min,
    }


def perspective_kwargs(config: PipelineConfig) -> dict[str, Any]:  # Any: keyword values of the step
    """Return the keyword arguments of ``correct_perspective`` (without the diagnostic pass).

    Args:
        config: Pipeline configuration (``perspective``, the lane layout, ``lanes``, ``alignment``).

    Returns:
        ``params``, ``layout``, ``lane_geometry`` and ``alignment``.
    """
    params = PerspectiveParams(**{name: getattr(config.perspective, name) for name in PERSPECTIVE_FIELDS})
    return {
        "params": params,
        "layout": lane_layout(config),
        "lane_geometry": lane_geometry_params(config),
        "alignment": alignment_kwargs(config)["params"],
    }


def diagnostic_config(config: PipelineConfig) -> PipelineConfig:
    """Return the configuration of the diagnostic pass of the perspective correction.

    The pass labels the lanes of the uncorrected data: no correction, native rate, no surroundings, Savitzky-Golay
    kinematics, the heuristic lane assignment, no stitching or imputation; everything else as configured.

    Args:
        config: Pipeline configuration.

    Returns:
        A modified copy.
    """
    diag = PipelineConfig.from_dict(config.to_dict())
    diag.perspective.correction = "none"
    diag.resampling.rate_hz = None
    diag.surroundings.enabled = False
    diag.kinematics.method = "savgol"
    diag.lane_change.enabled = True  # the offsets are measured on lane_fixed outside lane changes
    diag.lanes.enabled = diag.kinematics.enabled = True  # needed for lane_fixed, even if the caller disabled them
    diag.stitching.enabled = diag.imputation.enabled = False
    diag.lanes.assignment_method = "heuristic"
    return diag


__all__: list[str] = []  # private: only processing.pipeline uses these functions
