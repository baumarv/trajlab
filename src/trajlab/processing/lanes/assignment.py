# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Assign the lanes after the lane-change detection (pages 08 and 09 of the pipeline steps 01-10).

``assign_lanes`` is the entry function of both methods: it detects the lateral maneuvers (``detect_lane_changes``,
page 07), corrects the lane labels of the lane geometry (page 06) with the heuristic crossover correction
(``correction``, page 08) or the hidden Markov model (``hmm``, page 09), resolves conflicts between vehicles in one
lane and returns the classified event table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.processing.events.table import flag_near_road_end
from trajlab.processing.lane_changes.maneuvers import LaneChangeParams, detect_lane_changes
from trajlab.processing.lanes import hmm as lane_hmm
from trajlab.processing.lanes.correction import apply_lane_correction, resolve_in_lane_conflicts
from trajlab.processing.reference_line.projection import check_pos_lon_increasing
from trajlab.road_layout import LaneLayout
from trajlab.typing import EventFrame, TrackFrame

#: Values of ``LaneAssignmentParams.method``.
LANE_ASSIGNMENT_METHODS = ("heuristic", "hmm")


@dataclass(frozen=True)
class HmmLaneParams:
    """Parameters of the hidden-Markov-model lane assignment (``method="hmm"``); defaults of ``drone_hgv_paper``.

    Rates are per second and converted per sample with ``p = 1 - exp(-rate * dt)``.

    Attributes:
        rate_in_event: Rate [1/s] of a switch towards the detected side inside a detector interval. Defaults to 2.0.
        rate_background: Rate [1/s] of any other switch. Defaults to 1e-3.
        sigma_floor_m: Minimum lateral spread of a lane [m]. Defaults to 0.4.
        epsilon: Weight of the outlier floor in the emission. Defaults to 1e-3.
        emission_floor: ``"relative"`` or ``"uniform"`` (``hmm.emission_logprob``). Defaults to ``"relative"``.
        initial_geometry: ``"labels"`` (medians of the step 06 labels) or ``"tracker"`` (the step 06 lane centers,
            passed as ``lane_centers``). Defaults to ``"labels"``.
        zone_margin_m: Lane 0 is valid up to this distance [m] beyond an auxiliary-lane zone. Defaults to 10.0.
        merge_gap_s: Detector intervals closer than this [s] form one maneuver. Defaults to 1.0.
        max_dwell_s: A -> B -> A is collapsed to A if the time in B is at most this [s]. Defaults to 2.0.
        aux_lane_fallback: Keep lane 0 (center one lane width right of lane 1) when step 06 gave it no points.
            Defaults to True.
        conflict_margin_m: Margin [m] of the feasibility test of two vehicles in one lane. Defaults to 1.0.
        conflict_penalty: Log-penalty for the occupied lane on conflict frames. Defaults to log(1e-4).
        max_conflict_iterations: Re-decoding rounds. Defaults to 10.
        duplicate_min_overlap_sec: Minimum conflict length [s] of a suspected duplicate track. Defaults to 1.0.
        duplicate_min_confidence: Minimum lane confidence (0-1) of both vehicles of a duplicate. Defaults to 0.9.
        duplicate_max_lateral_m: Maximum lateral distance [m] of a duplicate. Defaults to 0.5.
        max_em_iterations: Alternating estimation of lane centers and labels. Defaults to 3.
        em_tolerance: Stop when less than this share of labels changes. Defaults to 0.001.
        em_bin_m: Bin length [m] of the center re-estimation. Defaults to 10.0.
        em_smooth_sigma_m: Gaussian smoothing [m] of the center profile. Defaults to 30.0.
        min_points_per_bin: Minimum points of a lane in a bin. Defaults to 10.
        conflict_damping: Damped conflict resolution (``conflict_min_duration_sec``, ``conflict_hold_sec``).
            Defaults to True.
        conflict_min_duration_sec: Shortest conflict episode [s] that is resolved. Defaults to 1.0.
        conflict_hold_sec: Shortest penalty window [s] of a re-assigned vehicle. Defaults to 2.0.
        min_aux_zone_m: Auxiliary-lane zones shorter than this [m] are not offered to the HMM. Defaults to 50.0.
    """

    rate_in_event: float = 2.0
    rate_background: float = 1e-3
    sigma_floor_m: float = 0.4
    epsilon: float = 1e-3
    emission_floor: str = "relative"
    initial_geometry: str = "labels"
    zone_margin_m: float = 10.0
    merge_gap_s: float = 1.0
    max_dwell_s: float = 2.0
    aux_lane_fallback: bool = True
    conflict_margin_m: float = 1.0
    conflict_penalty: float = float(np.log(1e-4))
    max_conflict_iterations: int = 10
    duplicate_min_overlap_sec: float = 1.0
    duplicate_min_confidence: float = 0.9
    duplicate_max_lateral_m: float = 0.5
    max_em_iterations: int = 3
    em_tolerance: float = 0.001
    em_bin_m: float = 10.0
    em_smooth_sigma_m: float = 30.0
    min_points_per_bin: int = 10
    conflict_damping: bool = True
    conflict_min_duration_sec: float = 1.0
    conflict_hold_sec: float = 2.0
    min_aux_zone_m: float = 50.0


@dataclass(frozen=True)
class LaneAssignmentParams:
    """Parameters of ``assign_lanes``; defaults of the preset ``drone_hgv_paper``.

    Attributes:
        method: ``"hmm"`` (hidden Markov model, page 09) or ``"heuristic"`` (crossover correction, page 08).
            Defaults to ``"hmm"``.
        lane_changes: Settings of the lane-change detector. Defaults to ``LaneChangeParams()``.
        resolve_conflicts: Resolve two vehicles in one lane at the same time. Defaults to True.
        keep_unresolved_lane: Keep the lane before the conflict resolution in ``lane_fixed_unresolved``. Defaults
            to False.
        edge_buffer_m: Events within this distance [m] of either road end are flagged ``near_road_end``. Defaults
            to 30.0.
        direction_consistency_min: Minimum share (0-1) of vehicles whose ``pos_lon`` increases. Defaults to 0.9.
        hmm: Parameters of the hidden Markov model. Defaults to ``HmmLaneParams()``.
    """

    method: str = "hmm"
    lane_changes: LaneChangeParams = field(default_factory=LaneChangeParams)
    resolve_conflicts: bool = True
    keep_unresolved_lane: bool = False
    edge_buffer_m: float = 30.0
    direction_consistency_min: float = 0.9
    hmm: HmmLaneParams = field(default_factory=HmmLaneParams)

    def __post_init__(self) -> None:
        """Check ``method``.

        Raises:
            ValueError: If ``method`` is not in ``LANE_ASSIGNMENT_METHODS``.
        """
        if self.method not in LANE_ASSIGNMENT_METHODS:
            raise ValueError(f"method must be one of {LANE_ASSIGNMENT_METHODS}, got {self.method!r}")


@dataclass(frozen=True, eq=False)
class LaneAssignmentResult:
    """Result of ``assign_lanes``.

    Attributes:
        tracks: The samples with the corrected lanes.
        events: One row per detected lateral maneuver, classified (``event_type``) and flagged ``near_road_end``;
            None for an empty input.
        hmm_geometry: The lane geometry of the hidden Markov model; None for the heuristic.
        em_history: One record per EM iteration of the hidden Markov model; empty for the heuristic.
        conflict_history: One record per conflict round of the hidden Markov model; empty for the heuristic.
    """

    tracks: TrackFrame
    events: EventFrame | None
    hmm_geometry: lane_hmm.LaneGeometry | None = None
    em_history: list[dict[str, float]] = field(default_factory=list)
    conflict_history: list[dict[str, int]] = field(default_factory=list)


def assign_lanes(
    tracks: TrackFrame,
    *,
    params: LaneAssignmentParams | None = None,
    layout: LaneLayout | None = None,
    lane_centers: pd.DataFrame | None = None,
    road_length_m: float | None = None,
) -> LaneAssignmentResult:
    """Detect the lane changes, correct the lane of every sample and resolve conflicts between vehicles.

    Entry function of pages 08 (heuristic) and 09 (hidden Markov model) of the pipeline steps 01-10
    (``docs/pipeline/08_lane_assignment_heuristic.md``, ``docs/pipeline/09_lane_assignment_hmm.md``). Requires the
    columns ``id``, ``datum``, ``pos_lon``, ``pos_lat`` [m], ``lane`` (``estimate_lane_geometry``) and ``speed``
    [km/h] (``reconstruct_kinematics``). Adds ``lane_fixed``, ``is_changing_lane``, ``is_lateral_excursion``,
    ``lane_conflict_resolved``, optionally ``lane_fixed_unresolved`` and, with the hidden Markov model,
    ``lane_confidence``, ``lane_posterior_margin``, ``suspected_duplicate_track`` and ``lane_conflict_unresolved``;
    ``lane`` is overwritten with ``lane_fixed``. Method: lane-change detection of Hofinger & Fellendorf (2023), then
    a crossover correction (heuristic) or a hidden Markov model with EM re-estimation of the lane centers.

    Example:
        >>> import trajlab
        >>> from trajlab.processing.kinematics import reconstruct_kinematics
        >>> from trajlab.processing.lanes import assign_lanes, estimate_lane_geometry
        >>> from trajlab.processing.reference_line import project_to_reference_line
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = project_to_reference_line(raw[raw["orientation"] > 0], ref_east)
        >>> tracks = estimate_lane_geometry(reconstruct_kinematics(tracks).tracks).tracks
        >>> result = assign_lanes(tracks, road_length_m=ref_east.length)
        >>> lanes, events = result.tracks, result.events

    Args:
        tracks: Samples of one direction of travel. Not modified.
        params: Parameters; None uses ``LaneAssignmentParams()``.
        layout: Number of main lanes and the zones of the site; None uses ``LaneLayout()`` (3 lanes, no zones).
        lane_centers: Lane centers of step 06 (``LaneGeometryResult.centers``), used by the hidden Markov model with
            ``initial_geometry="tracker"``. Defaults to None.
        road_length_m: Length of the road [m] for the ``near_road_end`` flag; None uses the largest ``pos_lon``.

    Returns:
        The tracks, the event table and, for the hidden Markov model, its geometry and histories.
    """
    params = params or LaneAssignmentParams()
    layout = layout or LaneLayout()
    if tracks.empty:
        return LaneAssignmentResult(tracks=tracks, events=None)
    require_columns(tracks, (C.ID, C.TIME, C.POS_LON, C.POS_LAT, C.LANE, C.SPEED), "assign_lanes")
    check_pos_lon_increasing(tracks, "assign_lanes", params.direction_consistency_min)
    if params.method == "hmm":
        return _assign_hmm(tracks, params, layout, lane_centers, road_length_m)
    return _assign_heuristic(tracks, params, layout, road_length_m)


def _assign_heuristic(
    df: TrackFrame, params: LaneAssignmentParams, layout: LaneLayout, road_length_m: float | None
) -> LaneAssignmentResult:
    """Run the heuristic assignment (page 08): detection, crossover correction, in-lane conflicts."""
    lc = params.lane_changes
    # 1. lane-change detection (inside, on the time zone-free copy) and the crossover correction
    df_corrected, df_lc, lane_centers = apply_lane_correction(
        df,
        lat_speed_threshold_mps=lc.lat_speed_threshold_mps,
        min_displacement_m=lc.min_displacement_m,
        median_kernel_sec=lc.median_kernel_sec,
        sewma_halfwidth_sec=lc.sewma_halfwidth_sec,
        sewma_width_sec=lc.sewma_width_sec,
    )
    if params.keep_unresolved_lane:
        df_corrected[C.LANE_FIXED_UNRESOLVED] = df_corrected[C.LANE_FIXED].to_numpy()
    # 2. conflicts of two vehicles in one lane
    if params.resolve_conflicts:
        df = resolve_in_lane_conflicts(df_corrected, lane_centers, aux_lane_zones=layout.auxiliary_lane_zones)
    else:  # evaluation only: no cross-vehicle re-assignment, no edge snapping
        df = df_corrected.assign(**{C.LANE_CONFLICT_RESOLVED: False})
    df[C.LANE] = df[C.LANE_FIXED]
    # 3. the event table of the native-rate detection; neighbors are added after the surroundings (add_event_neighbors)
    events = flag_near_road_end(df_lc, df, params.edge_buffer_m, road_length_m)
    return LaneAssignmentResult(tracks=df, events=events)


def _assign_hmm(
    df: TrackFrame,
    params: LaneAssignmentParams,
    layout: LaneLayout,
    lane_centers: pd.DataFrame | None,
    road_length_m: float | None,
) -> LaneAssignmentResult:
    """Run the hidden-Markov-model assignment (page 09): detection, EM decoding, conflict resolution."""
    lc, hmm = params.lane_changes, params.hmm
    # 1. lane-change detection
    intervals = detect_lane_changes(
        df,
        lat_speed_threshold_mps=lc.lat_speed_threshold_mps,
        min_displacement_m=lc.min_displacement_m,
        median_kernel_sec=lc.median_kernel_sec,
        sewma_halfwidth_sec=lc.sewma_halfwidth_sec,
        sewma_width_sec=lc.sewma_width_sec,
    )
    hmm_params = lane_hmm.HmmParams(
        rate_in_event=hmm.rate_in_event,
        rate_background=hmm.rate_background,
        sigma_floor_m=hmm.sigma_floor_m,
        epsilon=hmm.epsilon,
        emission_floor=hmm.emission_floor,  # type: ignore[arg-type]  # "relative" or "uniform"
        merge_gap_s=hmm.merge_gap_s,
        max_dwell_s=hmm.max_dwell_s,
        aux_lane_fallback=hmm.aux_lane_fallback,
    )
    detector: dict[str, Any] = dict(  # Any: keyword arguments of assign_lanes_hmm
        threshold_mps=lc.lat_speed_threshold_mps,
        median_kernel_sec=lc.median_kernel_sec,
        sewma_halfwidth_sec=lc.sewma_halfwidth_sec,
        sewma_width_sec=lc.sewma_width_sec,
    )
    df = df.sort_values([C.ID, C.TIME]).reset_index(drop=True)
    exclude = lane_hmm.interval_mask(df, intervals)
    # 2. initial lane geometry; zones too short for an auxiliary-lane centre are not offered to the HMM
    #    (min_aux_zone_m = 0 disables this)
    zones = [z for z in layout.auxiliary_lane_zones if z.lon_end - z.lon_start >= hmm.min_aux_zone_m]
    centers = lane_centers if lane_centers is not None else pd.DataFrame()
    if hmm.initial_geometry == "tracker" and len(centers):
        geometry = lane_hmm.geometry_from_tracker(centers, df, zones, exclude, hmm.sigma_floor_m)
    else:
        geometry = lane_hmm.geometry_from_labels(
            df, C.LANE, exclude, zones, hmm.em_bin_m, hmm.em_smooth_sigma_m,
            hmm.min_points_per_bin, hmm.sigma_floor_m, aux_fallback=hmm.aux_lane_fallback,
        )  # fmt: skip
    geometry.zone_margin_m = hmm.zone_margin_m
    geometry.extrapolate = not layout.lane_count_zones  # lanes that start/end are not extended
    # 3. EM: decode the lanes, re-estimate the lane centres
    df, events, geometry, em_history = lane_hmm.em_lane_assignment(
        df, intervals, geometry, hmm_params, detector, hmm.max_em_iterations, hmm.em_tolerance, hmm.em_bin_m,
        hmm.em_smooth_sigma_m, hmm.min_points_per_bin,
    )  # fmt: skip
    if params.keep_unresolved_lane:
        df[C.LANE_FIXED_UNRESOLVED] = df[C.LANE_FIXED].to_numpy()
    # 4. conflicts of two vehicles in one lane
    df, events, conflict_history = lane_hmm.resolve_conflicts_hmm(
        df, intervals, geometry, hmm_params, detector, events, hmm.conflict_margin_m, hmm.conflict_penalty,
        hmm.max_conflict_iterations if params.resolve_conflicts else 0, hmm.duplicate_min_overlap_sec,
        hmm.duplicate_min_confidence, hmm.duplicate_max_lateral_m,
        damping=(hmm.conflict_min_duration_sec, hmm.conflict_hold_sec) if hmm.conflict_damping else None,
    )  # fmt: skip
    df[C.LANE] = df[C.LANE_FIXED]
    # 5. the event table, flagged near the road ends
    flagged = flag_near_road_end(events, df, params.edge_buffer_m, road_length_m)
    return LaneAssignmentResult(df, flagged, geometry, em_history, conflict_history)


__all__ = [
    "HmmLaneParams",
    "LANE_ASSIGNMENT_METHODS",
    "LaneAssignmentParams",
    "LaneAssignmentResult",
    "assign_lanes",
]
