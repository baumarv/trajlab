# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Run the trajectory pipeline: an ordered list of steps with explicit contracts.

Each processing step is described by a small ``PipelineStep`` record: its
name, the columns it needs (``requires``), the columns that show it has
already run (``produces``), a switch that says whether the configuration
enables it, and the function that does the work. ``run_pipeline_detailed``
(and ``run_pipeline``, which returns only its tracks) simply walks through
the ordered list ``PIPELINE_STEPS``. This keeps the order of the steps and
the rules for skipping them in one place, so that a new step (or an
alternative method for an existing one) can be added without touching the
loop.

The work is done by the entry functions of the step packages, which take a DataFrame and keyword parameters and
know nothing of the configuration (``project_to_reference_line``, ``correct_perspective``,
``align_lateral_positions``, ``stitch_fragments``, ``impute_trajectories``, ``reconstruct_kinematics``,
``estimate_lane_geometry``, ``assign_lanes``, ``resample_tracks``, ``compute_surroundings``,
``enforce_platoon_consistency``, ``add_event_neighbors``). The private ``_run_<step>`` functions below read their
parameters from the configuration (``processing._config_adapter``), call them and keep the extra results in
``PipelineContext.artifacts``. Cache, progress (step statistics) and logging are done here, not in the steps.

Generic rules applied by the loop:

* A disabled step is bypassed.
* A step whose ``produces`` columns are all present already is skipped,
  unless ``cache="refresh"`` (``force_recalculate`` of ``run_steps``;
  incremental re-runs). Steps with an empty ``produces`` list (stitching,
  imputation, resampling) always run when enabled.
* A step that runs but misses one of its ``requires`` columns raises a
  ``ValueError`` naming the step and the missing columns.
* Every step that runs is logged with rows and vehicles before and after
  and its run time.

Conventions: ``pos_lon`` [m] runs along the travel direction, ``pos_lat`` [m]
is positive to the left; lane 0 is the auxiliary or ramp lane, 1 the
rightmost main lane, -1 not assigned; ``speed`` is in km/h, ``acceleration``
in m/s^2.
"""

from __future__ import annotations

import functools
import json
import logging
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from trajlab import conventions as C
from trajlab.config import PipelineConfig
from trajlab.metadata import RUN_METADATA_KEY
import trajlab.processing._config_adapter as _cfg
from trajlab.processing._common import EPS
from trajlab.processing.alignment import align_lateral_positions
from trajlab.processing.events.table import (
    EVENTS_ARTIFACT,
    add_event_neighbors,
    enrich_events_with_neighbours,
    flag_near_road_end,
)
from trajlab.processing.kinematics import reconstruct_kinematics, trim_track_ends, trim_track_ends_fixed
from trajlab.processing.kinematics.platoon import enforce_platoon_consistency
from trajlab.processing.lanes import assign_lanes, estimate_lane_geometry
from trajlab.processing.lanes.geometry_estimation import lane_geometry_diagnostics
from trajlab.processing.perspective import correct_perspective
from trajlab.processing.reference_line import project_to_reference_line
from trajlab.processing.reference_line.projection import check_pos_lon_increasing
from trajlab.processing.stitching import impute_trajectories, stitch_fragments
from trajlab.processing.surroundings import compute_surroundings, resample_tracks
from trajlab.typing import EventFrame, PathLike, TrackFrame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineStep:
    """Contract of one pipeline step.

    Attributes:
        name: Short name used in logs and errors.
        requires: Columns that must be present when the step runs.
        produces: Columns whose presence means the step has already run (it is then skipped unless
            ``cache="refresh"``). Empty for steps that always run when enabled.
        enabled: Function ``config -> bool`` telling whether the step is on.
        run: Function ``(df, config, context) -> df`` doing the work.
        extra_outputs: Further columns the step adds (documentation only).
    """

    name: str
    requires: tuple[str, ...]
    produces: tuple[str, ...]
    enabled: Callable[[PipelineConfig], bool]
    run: Callable[[TrackFrame, PipelineConfig, PipelineContext], TrackFrame]
    extra_outputs: tuple[str, ...] = ()


@dataclass
class PipelineContext:
    """Inputs and intermediate results shared between steps that are not columns.

    Attributes:
        ref_line: Reference line for Step 1 (projection).
        artifacts: Free-form results a step hands on to later steps (``*_ARTIFACT`` keys).
        step_stats: One record per step with rows/vehicles in and out, the run time and what happened (``ran``,
            ``skipped``, ``disabled``).
    """

    ref_line: LineString | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)  # Any: tables, dicts and objects of the steps
    step_stats: list[dict[str, Any]] = field(default_factory=list)  # Any: names, counts and times


#: Key of the per-vehicle Montanino & Punzo results (``TrackKinematics``) in ``PipelineContext.artifacts``; used to
#: write the 10 Hz reconstruction into the output grid.
MP_GRID_ARTIFACT = "mp_grid"

#: Key of the lane centres of step 06 (``km_bin``, ``lane``, ``center_y``; lanes numbered like the standardised labels)
#: in ``PipelineContext.artifacts``.
LANE_CENTERS_ARTIFACT = "lane_centers"
#: Key of the step 06 stability diagnostics (``lane_geometry_diagnostics``); "lane_geometry" is the HMM geometry.
LANE_GEOMETRY_ARTIFACT = "lane_geometry_diagnostics"

#: Key of the report of the platoon-consistency post-pass in ``PipelineContext.artifacts``.
PLATOON_ARTIFACT = "mp_platoon"

#: Key of the perspective-correction result in ``PipelineContext.artifacts`` (also in the run metadata).
PERSPECTIVE_ARTIFACT = "perspective"

#: Values of the ``cache`` argument: ``"use"`` skips a step whose output columns are present, ``"refresh"`` re-runs it.
CacheMode = Literal["use", "refresh"]


@dataclass(frozen=True, eq=False)
class PipelineResult:
    """Full result of ``run_pipeline_detailed``.

    Attributes:
        tracks: The processed trajectories (a ``TrackFrame``; all columns in ``docs/output_format.md``) with the run
            metadata in ``tracks.attrs["trajlab"]``.
        events: The lane-change event table (an ``EventFrame``; one row per lateral manoeuvre, see
            ``docs/output_format.md``), empty if Step 5 did not run.
        intermediates: Step name -> copy of the data after that step (only steps that ran; before rounding); empty
            unless ``keep_intermediates=True``.
    """

    tracks: TrackFrame
    events: EventFrame
    intermediates: dict[str, TrackFrame] = field(default_factory=dict)


# =============================================================================
# The steps: each wrapper reads its parameters from the configuration (``_config_adapter``), calls the entry
# function of the step and keeps the extra results in ``context.artifacts``.
# =============================================================================
def _run_projection(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """01: project onto the reference line (``project_to_reference_line``).

    Raises:
        ValueError: If ``context.ref_line`` is missing.
    """
    if context.ref_line is None:
        raise ValueError("ref_line is required when pos_lon and pos_lat are missing from input!")
    return project_to_reference_line(df, context.ref_line, **_cfg.projection_kwargs(config))


def _run_perspective(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """02: correct the lateral perspective displacement of tall vehicles (``correct_perspective``).

    The diagnostic passes of the estimate run the steps of this pipeline with ``_config_adapter.diagnostic_config``;
    the estimate goes to ``PERSPECTIVE_ARTIFACT``.
    """
    diag = _cfg.diagnostic_config(config)

    def label_lanes(tracks: TrackFrame) -> TrackFrame:
        """Diagnostic pass: the pipeline steps up to the lane assignment, without correction."""
        return run_steps(tracks, diag, PipelineContext(ref_line=context.ref_line))

    result = correct_perspective(df, label_lanes=label_lanes, **_cfg.perspective_kwargs(config))
    estimate = result.estimate
    context.artifacts[PERSPECTIVE_ARTIFACT] = estimate
    correction = config.perspective.correction
    if correction == "class_offset_empirical_view" and estimate.get("source") == "estimated":
        bounds, offsets = estimate["view_boundaries_m"], estimate["offset_view_m"]
        logger.info(
            f"HGV offset per view ({estimate['view_source']}): bounds {np.round(bounds).tolist()}, "
            f"offsets {np.round(offsets, 2).tolist()}"
        )
    elif correction == "joint_gmm":
        logger.info(
            f"Joint HGV offset ({estimate['scope']}): {estimate.get('delta_global', float('nan')):+.2f} m, "
            f"{estimate['runtime_s']:.1f} s"
        )
    return result.tracks


def _run_alignment(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """03: align the lateral positions to the lower road edge (``align_lateral_positions``)."""
    return align_lateral_positions(df, **_cfg.alignment_kwargs(config)).tracks


def _run_stitching(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """04: stitch fragments (``stitch_fragments``); the link records go to ``artifacts["stitch_links"]``."""
    result = stitch_fragments(df, **_cfg.stitching_kwargs(config))
    context.artifacts["stitch_links"] = result.links
    return result.tracks


def _run_imputation(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """04: re-grid every track and fill short gaps (``impute_trajectories``)."""
    # Imputation interpolates positions per vehicle (including utm_x/utm_y and the geometry) and drops
    # speed/acceleration, so the kinematics are always recomputed afterwards.
    return impute_trajectories(df, id_col=C.ID, **_cfg.imputation_kwargs(config))


def _run_kinematics(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """05: smooth the positions, derive speed and acceleration (``reconstruct_kinematics``).

    The Montanino & Punzo counters go to ``artifacts["mp_counters"]`` and the per-vehicle results to
    ``MP_GRID_ARTIFACT``.
    """
    result = reconstruct_kinematics(df, params=_cfg.kinematics_params(config))
    if result.spatial_corrected_share is not None:
        logger.info(f"Spatial correction: {result.spatial_corrected_share:.1%} of the rows on corrected lanes")
    if result.counters:
        context.artifacts.setdefault("mp_counters", {}).update(result.counters)
    if result.mp_tracks:
        context.artifacts.setdefault(MP_GRID_ARTIFACT, {}).update(result.mp_tracks)
    if "trim_track_ends" in result.counters:
        logger.info(f"MP track ends cut: {result.counters['trim_track_ends']}")
    return result.tracks


def _run_lanes(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """06: rolling GMM lane tracking (``estimate_lane_geometry``); centres and diagnostics to the artifacts."""
    result = estimate_lane_geometry(df, params=_cfg.lane_geometry_params(config), layout=_cfg.lane_layout(config))
    if result.diagnostics is not None:
        context.artifacts[LANE_CENTERS_ARTIFACT] = result.centers
        context.artifacts[LANE_GEOMETRY_ARTIFACT] = result.diagnostics
    return result.tracks


def _run_lane_correction(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """07-09: detect the lateral manoeuvres, correct the lanes and resolve conflicts (``assign_lanes``).

    The event table goes to ``EVENTS_ARTIFACT``; with the hidden Markov model its geometry and histories go to
    ``artifacts["lane_geometry"]``, ``["hmm_em_history"]`` and ``["hmm_conflict_history"]``.
    """
    result = assign_lanes(
        df,
        params=_cfg.lane_assignment_params(config),
        layout=_cfg.lane_layout(config),
        lane_centers=context.artifacts.get(LANE_CENTERS_ARTIFACT),
        road_length_m=context.ref_line.length if context.ref_line is not None else None,
    )
    if result.events is None:  # empty input
        return result.tracks
    if result.hmm_geometry is not None:
        context.artifacts["lane_geometry"] = result.hmm_geometry
        context.artifacts["hmm_em_history"] = result.em_history
        context.artifacts["hmm_conflict_history"] = result.conflict_history
    # The event table of the native-rate detection is the only one; it is enriched with the neighbours after the
    # surroundings (step lane_change_events).
    context.artifacts[EVENTS_ARTIFACT] = result.events
    return result.tracks


def _run_resampling(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """10: resample onto the output grid (``resample_tracks``); with Montanino & Punzo take its grid values."""
    if df.empty:
        return df
    use_mp = config.kinematics.method == "montanino_punzo"
    mp_tracks = context.artifacts.get(MP_GRID_ARTIFACT) if use_mp else None
    result = resample_tracks(df, mp_tracks=mp_tracks, **_cfg.resampling_kwargs(config))
    out = result.tracks
    if mp_tracks and not out.empty:
        rate, mp_rate = config.resampling.rate_hz, config.kinematics.mp.rate_hz
        if result.rows_from_mp_grid is None:
            logger.info(f"MP grid values not used: output rate {rate} Hz differs from mp.rate_hz {mp_rate} Hz")
        else:
            matched = result.rows_from_mp_grid
            context.artifacts.setdefault("mp_counters", {})["output_rows_from_grid"] = matched
            logger.info(f"MP grid values written to {matched} of {len(out)} output rows ({matched / len(out):.1%})")
    return out


def _run_surroundings(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """10: neighbours, headway, clearance and relative speed (``compute_surroundings``)."""
    if df.empty:
        return df
    check_pos_lon_increasing(df, "compute_surroundings", config.projection.direction_consistency_min)
    return compute_surroundings(df, **_cfg.surroundings_kwargs(config))


def _platoon_enabled(cfg: PipelineConfig) -> bool:
    """Return whether the platoon-consistency post-pass is on (Montanino & Punzo with ``platoon_consistency``)."""
    return cfg.kinematics.method == "montanino_punzo" and cfg.kinematics.mp.platoon_consistency


def _run_platoon_consistency(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """05/10: Montanino & Punzo platoon consistency, surroundings again (``enforce_platoon_consistency``)."""
    result = enforce_platoon_consistency(df, **_cfg.platoon_kwargs(config))
    if result.report is not None:
        context.artifacts[PLATOON_ARTIFACT] = result.report
    return result.tracks


def _run_event_enrichment(df: TrackFrame, config: PipelineConfig, context: PipelineContext) -> TrackFrame:
    """07: add the neighbours of the output to the events in ``EVENTS_ARTIFACT`` (``add_event_neighbors``).

    ``df`` is returned unchanged.
    """
    events = context.artifacts.get(EVENTS_ARTIFACT)
    if events is None or events.empty or df.empty:
        return df
    context.artifacts[EVENTS_ARTIFACT] = add_event_neighbors(events, df, tolerance_s=_cfg.event_tolerance_s(config))
    return df


#: The steps in execution order, named after the pages of ``docs/pipeline/`` (00 is the overview, 11 the
#: evaluation tools outside the chain). Pages 01-09 run at the native frame rate; resampling puts everything on
#: the common output grid before the surroundings (10). The ``run`` functions are the ``_run_<step>`` wrappers
#: above, which call the entry functions of the step packages.
PIPELINE_STEPS = (
    # 01 reference line and projection
    PipelineStep(
        name="projection",
        requires=(C.GEOMETRY,),
        produces=(C.POS_LON, C.POS_LAT),
        enabled=lambda cfg: cfg.projection.enabled,
        run=_run_projection,
        extra_outputs=(C.POS_LON_REF, C.REF_LINE_REVERSED),
    ),
    # 02 perspective correction
    PipelineStep(
        name="perspective",
        requires=(C.POS_LAT,),
        produces=(),
        enabled=lambda cfg: cfg.perspective.enabled,
        run=_run_perspective,
    ),
    # 03 road-edge alignment
    PipelineStep(
        name="alignment",
        requires=(C.POS_LON, C.POS_LAT),
        produces=(C.POS_LAT_RAW,),
        enabled=lambda cfg: cfg.alignment.enabled,
        run=_run_alignment,
        extra_outputs=(C.Y_CORRECTION,),
    ),
    # 04 stitching and imputation
    PipelineStep(
        name="stitching",
        requires=(C.ID, C.TIME, C.POS_LON, C.POS_LAT),
        produces=(),
        enabled=lambda cfg: cfg.stitching.enabled,
        run=_run_stitching,
    ),
    PipelineStep(
        name="imputation",
        requires=(C.ID, C.TIME, C.POS_LON, C.POS_LAT),
        produces=(),
        enabled=lambda cfg: cfg.imputation.enabled,
        run=_run_imputation,
        extra_outputs=(C.IS_IMPUTED,),
    ),
    # 05 kinematics
    PipelineStep(
        name="kinematics",
        requires=(C.ID, C.TIME, C.POS_LON, C.POS_LAT),
        produces=(C.SPEED, C.ACCELERATION),
        enabled=lambda cfg: cfg.kinematics.enabled,
        run=_run_kinematics,
        extra_outputs=(C.MP_RECONSTRUCTED,),
    ),
    # 06 lane geometry
    PipelineStep(
        name="lanes",
        requires=(C.ID, C.TIME, C.POS_LON, C.POS_LAT),
        produces=(C.LANE,),
        enabled=lambda cfg: cfg.lanes.enabled,
        run=_run_lanes,
    ),
    # 07 lane-change detection, 08 heuristic or 09 HMM lane assignment
    PipelineStep(
        name="lane_correction",
        requires=(C.ID, C.TIME, C.POS_LON, C.POS_LAT, C.LANE, C.SPEED),
        produces=(C.LANE_FIXED,),
        enabled=lambda cfg: cfg.lane_change.enabled,
        run=_run_lane_correction,
        extra_outputs=(
            C.IS_CHANGING_LANE,
            C.IS_LATERAL_EXCURSION,
            C.LANE_CONFLICT_RESOLVED,
            C.LANE_FIXED_UNRESOLVED,
            C.LANE_CONFIDENCE,
            C.LANE_POSTERIOR_MARGIN,
            C.SUSPECTED_DUPLICATE_TRACK,
            C.LANE_CONFLICT_UNRESOLVED,
        ),
    ),
    # 10 output grid and surroundings (platoon consistency: method in 05)
    PipelineStep(
        name="resampling",
        requires=(C.ID, C.TIME),
        produces=(),
        enabled=lambda cfg: cfg.resampling.rate_hz is not None,
        run=_run_resampling,
    ),
    PipelineStep(
        name="surroundings",
        requires=(C.ID, C.TIME, C.LANE, C.POS_LON, C.SPEED),
        produces=(C.ID_FRONT,),
        enabled=lambda cfg: cfg.surroundings.enabled,
        run=_run_surroundings,
        extra_outputs=tuple(
            f"{metric}_{pos}" for pos in C.NEIGHBOUR_POSITIONS for metric in ("id", "headway", "clearance", "rel_speed")
        ),
    ),
    PipelineStep(
        name="platoon_consistency",
        requires=(C.ID, C.TIME, C.POS_LON, C.SPEED, C.ACCELERATION, C.ID_FRONT),
        produces=(),
        enabled=_platoon_enabled,
        run=_run_platoon_consistency,
    ),
    # 07 lane-change events: neighbour attributes from the output grid
    PipelineStep(
        name="lane_change_events",
        requires=(C.ID, C.TIME),
        produces=(),
        enabled=lambda cfg: cfg.lane_change.enabled,
        run=_run_event_enrichment,
    ),
)


#: Keyword arguments that only the signature before ``cache`` has; they select ``_run_pipeline_legacy``.
_LEGACY_KEYWORDS = frozenset({"force_recalculate", "return_events", "return_intermediates"})


def _dispatch_legacy_form(func: Callable[..., TrackFrame]) -> Callable[..., Any]:
    """Route calls in the signature before ``cache`` to ``_run_pipeline_legacy``, all others to ``func``."""

    # The signature before cache was run_pipeline(gdf, ref_line, config, force_recalculate, metadata_path,
    # return_events, return_intermediates) and returned a frame or a tuple. Calls in that form (an argument beyond
    # config by position, or force_recalculate=, return_events=, return_intermediates= by keyword) keep their old
    # return values without a warning.
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:  # Any: the arguments and return values of both forms
        if len(args) > 3 or _LEGACY_KEYWORDS & kwargs.keys():
            return _run_pipeline_legacy(*args, **kwargs)
        return func(*args, **kwargs)

    return wrapper


@_dispatch_legacy_form
def run_pipeline(
    gdf: gpd.GeoDataFrame,
    ref_line: LineString | None = None,
    config: PipelineConfig | None = None,
    *,
    cache: CacheMode = "use",
    metadata_path: PathLike | None = None,
) -> TrackFrame:
    """Run the complete trajectory preprocessing and lane-matching pipeline and return the processed tracks.

    The same run as ``run_pipeline_detailed``, which also returns the lane-change event table and, on request, the
    data after every step.

    Args:
        gdf: Trajectory points. At minimum ``id`` (vehicle identifier), ``datum`` (datetime time stamps), and either
            ``geometry`` (UTM points) or pre-computed ``pos_lon``/``pos_lat`` columns. Not modified.
        ref_line: Shapely ``LineString`` along the road in the same CRS as ``gdf``. Required for Step 1
            (projection); can be omitted if ``pos_lon``/``pos_lat`` are already present.
        config: Configuration of the steps and their parameters; None uses ``PipelineConfig()`` with all standard
            steps enabled.
        cache: ``"use"`` skips a step whose output columns are already in ``gdf`` (resume from an intermediate
            result); ``"refresh"`` re-runs every enabled step.
        metadata_path: Path of a JSON sidecar file for the run metadata; None writes no file.

    Returns:
        The processed GeoDataFrame (a ``TrackFrame``; all columns in ``docs/output_format.md``) with the run metadata
        in ``attrs["trajlab"]``. An empty input is returned as an empty copy.

    Raises:
        ValueError: If ``cache`` is not ``"use"`` or ``"refresh"``, or a step that runs misses a required column (or
            ``ref_line`` for the projection). Raised by the callee ``run_pipeline_detailed``.
    """  # noqa: DOC502
    return run_pipeline_detailed(gdf, ref_line, config, cache=cache, metadata_path=metadata_path).tracks


def run_pipeline_detailed(
    gdf: gpd.GeoDataFrame,
    ref_line: LineString | None = None,
    config: PipelineConfig | None = None,
    *,
    cache: CacheMode = "use",
    metadata_path: PathLike | None = None,
    keep_intermediates: bool = False,
) -> PipelineResult:
    """Run the complete trajectory preprocessing and lane-matching pipeline; return tracks, events and intermediates.

    Executes the steps of ``PIPELINE_STEPS`` in order; each can be enabled,
    disabled, or skipped via the ``config`` flags and the presence of its
    output columns in the input data (see the module docstring for the
    rules).

    **Incremental execution**: If the output columns of a step are already
    present in the input DataFrame and ``cache`` is ``"use"``,
    that step is skipped automatically. This allows the pipeline to resume
    from an intermediate result without recomputing completed work.

    **Minimum required input**: ``id`` (int), ``datum`` (datetime), and
    ``geometry`` (UTM Point). ``docs/output_format.md`` lists the input and output columns.

    Pipeline steps in order:

    1. **projection** (Step 1): Projects UTM geometry to Frenet coordinates
       ``pos_lon`` and ``pos_lat`` along ``ref_line``, normalised to the
       direction of travel, and clamps 1 m at both ends of the line.
    2. **perspective** (optional): Lateral perspective correction of tall
       vehicles.
    3. **alignment** (Step 2): Horizontalises lateral positions to the right
       road edge.
    4. **stitching** (optional): Connects split vehicle track fragments.
    5. **imputation** (optional): Re-grids each track and fills short gaps.
    6. **kinematics** (Step 3): Savitzky-Golay smoothing or the Montanino &
       Punzo reconstruction, ``speed`` (km/h) and ``acceleration`` (m/s^2).
    7. **lanes** (Step 4): Rolling GMM lane tracking, lanes numbered from
       the right.
    8. **lane_correction** (Step 5): Crossover correction (heuristic or HMM)
       and space-time conflict resolution (``lane_fixed``,
       ``is_changing_lane``).
    9. **resampling**: Common output grid (``resampling.rate_hz``, 10 Hz).
    10. **surroundings** (Step 6): Headway, clearance and relative speed for
        the 6 surrounding positions.
    11. **platoon_consistency** (optional, Montanino & Punzo): Spacing
        constraints, then Step 6 again.
    12. **lane_change_events**: Adds the neighbour attributes from the output
        grid to the lane-change event table of Step 5 (see
        ``enrich_events_with_neighbours``). The events themselves are
        detected once, in Step 5 at the native frame rate.

    Finally, all float64 columns are rounded to ``config.round_decimals``
    decimals (2 by default; ``None`` disables rounding).

    **Reproducibility**: the run metadata (configuration, library version and
    git commit, dependency versions, rows and vehicles per step, timestamp;
    see ``build_run_metadata``) is attached to the tracks as
    ``tracks.attrs["trajlab"]`` (read it with ``trajlab.metadata.run_metadata``) and, if
    ``metadata_path`` is given, written there as a JSON file. No columns are added.

    Args:
        gdf: Trajectory points. At minimum ``id`` (vehicle identifier), ``datum`` (datetime time stamps), and either
            ``geometry`` (UTM points) or pre-computed ``pos_lon``/``pos_lat`` columns. Not modified.
        ref_line: Shapely ``LineString`` along the road in the same CRS as ``gdf``. Required for Step 1
            (projection); can be omitted if ``pos_lon``/``pos_lat`` are already present.
        config: Configuration of the steps and their parameters; None uses ``PipelineConfig()`` with all standard
            steps enabled.
        cache: ``"use"`` skips a step whose output columns are already in ``gdf`` (resume from an intermediate
            result); ``"refresh"`` re-runs every enabled step.
        metadata_path: Path of a JSON sidecar file for the run metadata; None writes no file.
        keep_intermediates: Keep a copy of the data after every step that ran (``PipelineResult.intermediates``);
            costs one copy of the data per step.

    Returns:
        The ``PipelineResult`` with the processed ``tracks``, the lane-change ``events`` (empty if Step 5 did not run)
        and the ``intermediates``. An empty input gives an empty copy of it, an empty event table and no
        intermediates.

    Raises:
        ValueError: If ``cache`` is not ``"use"`` or ``"refresh"``, or if a step that runs misses a required column
            (or ``ref_line`` for the projection); the latter is raised by the callee ``run_steps`` and the step
            functions it runs (e.g. the projection).
    """
    if cache not in ("use", "refresh"):
        raise ValueError(f"cache must be 'use' or 'refresh', not {cache!r}")
    if config is None:
        config = PipelineConfig()

    df = gdf.copy()
    intermediates: dict[str, TrackFrame] = {}
    if df.empty:
        return PipelineResult(tracks=df, events=pd.DataFrame(), intermediates=intermediates)

    context = PipelineContext(ref_line=ref_line)
    df = run_steps(
        df,
        config,
        context,
        force_recalculate=cache == "refresh",
        intermediates=intermediates if keep_intermediates else None,
    )

    if config.round_decimals is not None:
        for col in df.columns:
            if df[col].dtype == np.float64:
                df[col] = df[col].round(config.round_decimals)

    run_metadata = build_run_metadata(config, context, gdf, df)
    df.attrs[RUN_METADATA_KEY] = run_metadata
    if metadata_path is not None:
        Path(metadata_path).write_text(json.dumps(run_metadata, indent=2, default=str) + "\n", encoding="utf-8")
        logger.info(f"Run metadata written to {metadata_path}")
    events = context.artifacts.get(EVENTS_ARTIFACT, pd.DataFrame())
    return PipelineResult(tracks=df, events=events, intermediates=intermediates)


def run_steps(
    df: TrackFrame,
    config: PipelineConfig,
    context: PipelineContext,
    steps: Sequence[PipelineStep] = PIPELINE_STEPS,
    force_recalculate: bool = False,
    intermediates: dict[str, TrackFrame] | None = None,
) -> TrackFrame:
    """Run ``steps`` in order on ``df`` with the generic skip/require/log rules.

    Args:
        df: Working copy of the trajectory data.
        config: Pipeline configuration.
        context: Shared non-column inputs and results; ``step_stats`` is filled with one record per step.
        steps: Ordered steps.
        force_recalculate: Re-run steps whose ``produces`` columns exist.
        intermediates: If given, a copy of the data after every step that ran is stored under the step name.

    Returns:
        The processed data.

    Raises:
        ValueError: If a step that runs misses one of its ``requires`` columns.
    """
    for step in steps:
        stats: dict[str, Any] = {"step": step.name, "rows_in": len(df), "vehicles_in": _n_vehicles(df)}
        if not step.enabled(config):
            logger.info(f"Bypassing step '{step.name}': disabled in config.")
            stats.update(status="disabled", rows_out=len(df), vehicles_out=stats["vehicles_in"], seconds=0.0)
            context.step_stats.append(stats)
            continue
        if step.produces and all(col in df.columns for col in step.produces) and not force_recalculate:
            logger.info(f"Skipping step '{step.name}': {', '.join(step.produces)} already present.")
            stats.update(status="skipped", rows_out=len(df), vehicles_out=stats["vehicles_in"], seconds=0.0)
            context.step_stats.append(stats)
            continue
        missing = [col for col in step.requires if col not in df.columns]
        if missing:
            raise ValueError(
                f"Pipeline step '{step.name}' needs the column(s) {missing}, which are missing. "
                f"Enable the step that creates them or add them to the input."
            )

        start = time.perf_counter()
        df = step.run(df, config, context)
        seconds = time.perf_counter() - start
        stats.update(status="ran", rows_out=len(df), vehicles_out=_n_vehicles(df), seconds=round(seconds, 3))
        context.step_stats.append(stats)
        if intermediates is not None:
            intermediates[step.name] = df.copy()
        logger.info(
            f"Step '{step.name}': rows {stats['rows_in']} -> {stats['rows_out']}, "
            f"vehicles {stats['vehicles_in']} -> {stats['vehicles_out']}, {seconds:.2f} s"
        )
    return df


def _n_vehicles(df: pd.DataFrame) -> int:
    """Return the number of distinct vehicle IDs (0 without an ``id`` column)."""
    return int(df[C.ID].nunique()) if C.ID in df.columns else 0


#: Packages whose versions are recorded in the run metadata.
METADATA_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "shapely", "geopandas", "networkx")


def build_run_metadata(
    config: PipelineConfig, context: PipelineContext, df_in: TrackFrame, df_out: TrackFrame
) -> dict[str, Any]:  # Any: JSON-compatible values
    """Collect what is needed to reproduce a pipeline run.

    Args:
        config: The configuration used.
        context: The run context (its ``step_stats`` and some artifacts are included).
        df_in: Input data.
        df_out: Output data.

    Returns:
        A JSON-compatible dict with the time stamp (UTC), library version and git commit, Python and dependency
        versions, the full configuration, input/output row and vehicle counts, one record per step and the
        ``perspective``, ``lane_geometry`` and ``mp_counters`` results (None if absent).
    """
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library": {
            "name": "trajlab",
            "version": _library_version(),
            "git_commit": _library_git_commit(),
        },
        "python": platform.python_version(),
        "dependencies": {name: _package_version(name) for name in METADATA_PACKAGES},
        "config": config.to_dict(),
        "input": {"rows": int(len(df_in)), "vehicles": _n_vehicles(df_in)},
        "output": {"rows": int(len(df_out)), "vehicles": _n_vehicles(df_out)},
        "steps": context.step_stats,
        "perspective": context.artifacts.get(PERSPECTIVE_ARTIFACT),
        "lane_geometry": context.artifacts.get(LANE_GEOMETRY_ARTIFACT),
        "mp_counters": context.artifacts.get("mp_counters"),
    }


def _package_version(name: str) -> str | None:
    """Return the installed version of the distribution ``name``, or None if it is not installed."""
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _library_version() -> str:
    """Return the version of the library (installed distribution, else the source-tree version)."""
    from trajlab import __version__

    return __version__


def _library_git_commit() -> str | None:
    """Return the git commit of the library checkout, or None if it is not a git checkout."""
    try:
        result = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _run_pipeline_legacy(
    gdf: gpd.GeoDataFrame,
    ref_line: LineString | None = None,
    config: PipelineConfig | None = None,
    force_recalculate: bool = False,
    metadata_path: PathLike | None = None,
    return_events: bool = False,
    return_intermediates: bool = False,
) -> Any:  # Any: the frame, or the tuple the return_* flags select
    """Run the pipeline in the signature before ``cache``: the frame, or a tuple with events and intermediates."""
    result = run_pipeline_detailed(
        gdf,
        ref_line,
        config,
        cache="refresh" if force_recalculate else "use",
        metadata_path=metadata_path,
        keep_intermediates=return_intermediates,
    )
    out = (result.tracks, result.events) if return_events else (result.tracks,)
    if return_intermediates:
        return (*out, result.intermediates)
    return out if return_events else result.tracks


__all__ = [
    "CacheMode",
    "EPS",
    "EVENTS_ARTIFACT",
    "LANE_CENTERS_ARTIFACT",
    "LANE_GEOMETRY_ARTIFACT",
    "METADATA_PACKAGES",
    "MP_GRID_ARTIFACT",
    "PERSPECTIVE_ARTIFACT",
    "PIPELINE_STEPS",
    "PLATOON_ARTIFACT",
    "PipelineContext",
    "PipelineResult",
    "PipelineStep",
    "build_run_metadata",
    "enrich_events_with_neighbours",
    "flag_near_road_end",
    "lane_geometry_diagnostics",
    "run_pipeline",
    "run_pipeline_detailed",
    "run_steps",
    "trim_track_ends",
    "trim_track_ends_fixed",
]
