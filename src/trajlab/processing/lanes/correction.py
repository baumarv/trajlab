# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Correct the lane assignment with the detected lateral manoeuvres and resolve in-lane conflicts.

``apply_lane_correction`` classifies each detected lateral manoeuvre (``detect_lane_changes``) as a lane change
or a lateral excursion and sets the corrected lane ``lane_fixed`` between the crossovers of the lane changes;
``resolve_in_lane_conflicts`` reassigns vehicles that overlap in the same lane at the same time. The lane-change
detector itself lives in ``processing.lane_changes`` and is re-exported here.

Conventions: ``pos_lon`` [m] runs along the travel direction, ``pos_lat`` [m] is positive to the left; lane 0 is the
auxiliary or ramp lane, 1 the rightmost main lane (increasing to the left), -1 not assigned.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab import conventions as C
from trajlab.typing import EventFrame, FloatArray, TrackFrame

if TYPE_CHECKING:
    from trajlab.road_layout import AuxLaneZone

logger = logging.getLogger(__name__)


# ==============================================================================
# 0. LANE AXIS ORIENTATION
# ==============================================================================
def estimate_lane_axis_sign(
    df_points: TrackFrame,
    lane_col: str = C.LANE,
    lat_col: str = C.POS_LAT,
) -> int:
    """Determine whether the lateral coordinate grows with the lane index.

    Two conventions meet in this package and they are not the same thing.
    ``compute_surroundings`` names a neighbour "left" when it sits at
    ``lane + 1`` and "right" at ``lane - 1``: a **lane-index** convention.
    Manoeuvre detection can only see the **lateral coordinate**, and whether a
    vehicle moving towards a larger ``pos_lat`` moves towards a larger or a
    smaller lane index is a property of how the dataset was built, not
    something either module may assume.

    Getting it backwards does not fail loudly. The manoeuvre is still detected
    and its start and end lanes are still right, because those are read from
    the lane column. Only the neighbours *in the target lane at the start of
    the manoeuvre* are read from the wrong side. On an edge lane that yields
    NaN; anywhere else it yields the neighbours of the lane the vehicle was
    moving away from, which looks entirely plausible in the output.

    The relation is therefore measured rather than assumed: the sign of the
    slope of the per-lane median lateral position against the lane index.

    Since lane IDs follow ``conventions`` (lane 1 rightmost, increasing to
    the left) and ``pos_lat > 0`` is left of travel, the pipeline itself no
    longer needs this; the function is kept as a diagnostic, and returns
    ``+1`` for any output that follows the conventions.

    Args:
        df_points: Trajectory samples with a lane column and a lateral coordinate.
        lane_col: Column of the lane index.
        lat_col: Column of the lateral coordinate [m]. Must be the absolute lateral position, not an offset from the
            lane centre: an offset has the same median in every lane and carries no slope.

    Returns:
        ``+1`` if the lateral coordinate grows with the lane index, ``-1`` if it falls. Falls back to ``+1`` when a
        column is missing or fewer than two lanes are present, that being the convention of a lateral axis measured
        from the right-hand road edge with lane indices counting towards the left.
    """
    if lane_col not in df_points.columns or lat_col not in df_points.columns:
        return 1

    per_lane = df_points.groupby(lane_col)[lat_col].median().dropna()
    per_lane = per_lane[per_lane.index.notna()]
    if len(per_lane) < 2:
        return 1

    lanes = per_lane.index.values.astype(float)
    lats: FloatArray = per_lane.values.astype(float)  # type: ignore[assignment]  # pandas-stubs: .values may be an ExtensionArray
    slope = float(np.polyfit(lanes, lats, 1)[0])
    return -1 if slope < 0 else 1


from trajlab.processing.lane_changes import (  # noqa: E402, F401 - re-exported
    SEWMA_WIDTH_DEFAULT_SEC,
    sewma_alpha,
    sewma_width_from_alpha,
    sewma_filter,
    _odd_samples,
    smooth_lateral_speed,
    _find_maneuver_boundaries_worker,
    detect_lane_changes,
)


def get_closest_lane(pos_lat: float, lane_centers: Mapping[int, float]) -> int:
    """Return the lane whose centre is closest to a lateral position.

    Args:
        pos_lat: Lateral position [m].
        lane_centers: Lane ID -> lateral centre [m].

    Returns:
        The lane ID with the smallest ``|pos_lat - centre|`` (the first one in ``lane_centers`` order on ties).
    """
    return min(lane_centers.keys(), key=lambda L: abs(pos_lat - lane_centers[L]))


#: ``event_type`` of a detected interval that changes the lane.
EVENT_LANE_CHANGE = "lane_change"
#: ``event_type`` of a detected interval that returns to the same lane (in-lane move or aborted lane change).
EVENT_LATERAL_EXCURSION = "lateral_excursion"


def _adjacent_center(start_center: float, direction: int, lane_centers: Mapping[int, float]) -> float | None:
    """Return the centre [m] of the next lane in ``direction`` (+1 = larger pos_lat) from ``start_center``, or None."""
    centers = sorted(lane_centers.values())
    if direction == C.LC_LEFT:
        larger = [c for c in centers if c > start_center]
        return larger[0] if larger else None
    smaller = [c for c in centers if c < start_center]
    return smaller[-1] if smaller else None


def _segment_lanes(
    times: npt.NDArray[np.datetime64],
    lat: FloatArray,
    crossovers: Sequence[Any],  # Any: crossover time stamps (Timestamp or datetime64)
    lane_centers: Mapping[int, float],
) -> npt.NDArray[np.int_]:
    """Return the lane per sample: the lane nearest to the mean pos_lat of each segment between crossovers."""
    segment_indices = np.searchsorted(np.asarray(sorted(crossovers), dtype=times.dtype), times)
    lanes = np.empty(len(times), dtype=int)
    for seg_idx in np.unique(segment_indices):
        mask = segment_indices == seg_idx
        lanes[mask] = get_closest_lane(lat[mask].mean(), lane_centers)
    return lanes


def _crossover_time(
    row: pd.Series,
    times_iv: npt.NDArray[np.datetime64],
    lat_iv: FloatArray,
    lane_centers: Mapping[int, float],
) -> Any:  # Any: a datetime64 from times_iv or the event's Timestamp time_lc
    """Return the crossover time of a lane change (unchanged rule).

    The first sample in the interval beyond the midpoint between the centres
    of the raw lanes at the start and the end of the interval; if there is
    none (e.g. both raw lanes are the same), the time of peak lateral speed
    (``time_lc``).
    """
    l_start, l_end = int(row["lane_start"]), int(row["lane_end"])
    if l_start in lane_centers and l_end in lane_centers and len(lat_iv):
        boundary = (lane_centers[l_start] + lane_centers[l_end]) / 2.0
        beyond = lat_iv >= boundary if lane_centers[l_start] < lane_centers[l_end] else lat_iv <= boundary
        if beyond.any():
            return times_iv[np.argmax(beyond)]
    return row["time_lc"]


def _classify_vehicle_events(
    df_veh: TrackFrame, veh_events: EventFrame, lane_centers: Mapping[int, float]
) -> EventFrame:
    """Classify one vehicle's detected intervals into lane changes and lateral excursions.

    See ``apply_lane_correction`` for the rule. Returns ``veh_events`` with
    the columns ``event_type``, ``time_cross``, ``lane_before``,
    ``lane_after`` and ``max_lateral_offset_m``.
    """
    times = df_veh[C.TIME].to_numpy()
    lat = df_veh[C.POS_LAT].to_numpy(dtype=float)
    ev = veh_events.copy()
    crosses, t_cross, offsets = [], [], []
    for _, row in ev.iterrows():
        in_interval = (times >= row["time_start"]) & (times <= row["time_end"])
        lat_iv = lat[in_interval]
        start_lane = get_closest_lane(lat_iv[0], lane_centers) if len(lat_iv) else None
        start_center = lane_centers[start_lane] if start_lane is not None else np.nan
        adjacent = _adjacent_center(start_center, row["lc_direction"], lane_centers) if len(lat_iv) else None
        # Classification: does the interval cross the boundary to the
        # adjacent lane in the direction of the movement?
        crossing_time = pd.NaT
        if adjacent is not None:
            boundary = (start_center + adjacent) / 2.0
            beyond = lat_iv >= boundary if row["lc_direction"] == C.LC_LEFT else lat_iv <= boundary
            if beyond.any():
                crossing_time = times[in_interval][np.argmax(beyond)]
        crosses.append(not pd.isna(crossing_time))
        # Crossover used for the segmentation: unchanged rule, see _crossover_time.
        t_cross.append(_crossover_time(row, times[in_interval], lat_iv, lane_centers))
        offset = lat_iv - start_center
        offsets.append(float(offset[np.argmax(np.abs(offset))]) if len(offset) else np.nan)

    ev["time_cross"] = pd.to_datetime(pd.Series(t_cross, index=ev.index, dtype="object"))
    ev["_crosses"] = crosses
    ev["max_lateral_offset_m"] = offsets

    # Provisional lane changes split the track; a lane change whose lane
    # before equals the lane after is an excursion. Repeat until stable,
    # because dropping a crossover changes the neighbouring segments.
    is_lc = ev["_crosses"].to_numpy().copy()
    lanes = _segment_lanes(times, lat, [], lane_centers)
    for _ in range(len(ev) + 1):
        lanes = _segment_lanes(times, lat, list(ev.loc[is_lc, "time_cross"]), lane_centers)
        before, after = [], []
        for _, row in ev.iterrows():
            idx_before = np.searchsorted(times, np.datetime64(row["time_start"]), side="left") - 1
            idx_after = np.searchsorted(times, np.datetime64(row["time_end"]), side="right")
            # A track that starts (ends) inside the interval has no sample
            # before (after) it: use the lane nearest to its first (last)
            # observed position instead.
            before.append(lanes[idx_before] if idx_before >= 0 else get_closest_lane(lat[0], lane_centers))
            after.append(lanes[idx_after] if idx_after < len(times) else get_closest_lane(lat[-1], lane_centers))
        new_is_lc = is_lc & (np.asarray(before) != np.asarray(after))
        if (new_is_lc == is_lc).all():
            break
        is_lc = new_is_lc
    ev["lane_before"] = before
    ev["lane_after"] = after
    ev["event_type"] = np.where(is_lc, EVENT_LANE_CHANGE, EVENT_LATERAL_EXCURSION)
    ev.loc[~is_lc, "time_cross"] = pd.NaT
    ev.loc[is_lc, "max_lateral_offset_m"] = np.nan
    return ev.drop(columns=["_crosses"])


def apply_lane_correction(
    df: TrackFrame,
    lat_speed_threshold_mps: float = 0.1,
    min_displacement_m: float = 1.5,
    median_kernel_sec: float = 0.167,
    sewma_halfwidth_sec: float = 0.5,
    alpha: float | None = None,
    sewma_width_sec: float = SEWMA_WIDTH_DEFAULT_SEC,
) -> tuple[TrackFrame, EventFrame, dict[int, float]]:
    """Classify the lateral manoeuvres and correct the lane assignment at the crossovers.

    Runs ``detect_lane_changes`` to find the lateral manoeuvre intervals
    of every vehicle and classifies each interval:

    * ``"lane_change"``: during the interval the lateral position crosses the
      boundary between the start-lane centre and the next lane centre in the
      direction of the movement, *and* the corrected lane (``lane_fixed``)
      before ``time_start`` differs from the one after ``time_end``. For a
      track that starts (ends) inside the interval, the lane nearest to its
      first (last) observed position counts as the lane before (after).
    * ``"lateral_excursion"``: otherwise. This includes moves that stay
      inside a lane and aborted lane changes: a vehicle that crosses the
      boundary during the interval but then returns (slowly enough that the
      return is not detected as a manoeuvre of its own) has the same lane
      before and after, so the interval is an excursion. A return that is
      fast enough to be detected is a second interval; the two crossings then
      form a lane change and a lane change back.

    Only lane changes create crossover points and set ``is_changing_lane``.
    The crossover is the first sample beyond the boundary midpoint between
    the two lane centres. Between crossovers, ``lane_fixed`` is the lane whose
    centre is nearest to the segment's mean ``pos_lat``. Excursions leave
    ``lane_fixed`` unchanged and set ``is_lateral_excursion`` for their window.

    Vehicles without any lane change are handled by comparing the lateral
    median at the start vs. end of the trajectory. If they differ (a lane
    change too slow to be detected), a single crossover is placed where the
    boundary is crossed (the middle sample if it never is); its direction comes from the lane-centre positions, and
    ``is_changing_lane`` is set within 3 s of it. Vehicles whose start and end lanes agree get the lane nearest to
    their median ``pos_lat`` throughout.

    Lane centres are the median ``pos_lat`` of the lanes with more than 100 samples (the auxiliary lane with any
    number; all assigned lanes if none qualifies).

    Args:
        df: Trajectory samples with at least ``id``, ``datum``, ``pos_lon``, ``pos_lat``, ``lane`` and ``speed``.
            It is not modified.
        lat_speed_threshold_mps: Detection threshold on the smoothed lateral speed [m/s]
            (``detect_lane_changes``).
        min_displacement_m: Minimum lateral displacement of an interval [m] (``detect_lane_changes``).
        median_kernel_sec: Width of the median filter [s] (``detect_lane_changes``).
        sewma_halfwidth_sec: Half-width of the SEWMA kernel [s] (``detect_lane_changes``).
        alpha: Deprecated per-sample SEWMA decay factor (see ``detect_lane_changes``); None uses
            ``sewma_width_sec``.
        sewma_width_sec: SEWMA kernel width [s].

    Returns:
        ``(df_corrected, events, lane_centers)``:

        - ``df_corrected``: the samples sorted by ``id`` and time with the added columns ``lane_fixed`` (corrected
            lane), ``is_changing_lane`` and ``is_lateral_excursion`` (bool).
        - ``events``: one row per detected interval (``detect_lane_changes`` columns) plus ``event_type``
            (``EVENT_LANE_CHANGE`` or ``EVENT_LATERAL_EXCURSION``), ``time_cross`` (boundary crossing, lane changes
            only), ``lane_before`` / ``lane_after`` (``lane_fixed`` just before ``time_start`` / just after
            ``time_end``) and ``max_lateral_offset_m`` [m] (excursions only: the largest signed offset from the
            start-lane centre in the interval, positive = left). Time columns keep the time zone of ``df``.
        - ``lane_centers``: lane ID -> median lateral position [m].
    """
    df = df.copy()
    tz_info = df[C.TIME].dt.tz
    if tz_info is not None:
        df[C.TIME] = df[C.TIME].dt.tz_localize(None)

    # Lanes with enough points to have a reliable centre. The auxiliary lane
    # comes from explicitly configured zones, so it counts with any support.
    assigned = sorted(int(L) for L in df[C.LANE].unique() if L >= C.AUX_LANE)
    unique_lanes = [L for L in assigned if L == C.AUX_LANE or (df[C.LANE] == L).sum() > 100]
    if not unique_lanes:
        unique_lanes = assigned

    lane_centers = {}
    for L in unique_lanes:
        lane_points = df[df[C.LANE] == L][C.POS_LAT]
        lane_centers[L] = float(lane_points.median())

    df_lc = detect_lane_changes(
        df,
        lat_speed_threshold_mps=lat_speed_threshold_mps,
        alpha=alpha,
        min_displacement_m=min_displacement_m,
        median_kernel_sec=median_kernel_sec,
        sewma_halfwidth_sec=sewma_halfwidth_sec,
        sewma_width_sec=sewma_width_sec,
    )

    df = df.sort_values(by=[C.ID, C.TIME]).copy()
    df[C.LANE_FIXED] = df[C.LANE].copy()
    df[C.IS_CHANGING_LANE] = False
    df[C.IS_LATERAL_EXCURSION] = False

    df_list = []
    classified = []

    for vehicle_id, df_veh in df.groupby(C.ID):
        df_veh = df_veh.copy()
        n_pts = len(df_veh)
        if n_pts == 0:
            continue

        veh_events = df_lc[df_lc[C.ID] == vehicle_id].sort_values(by="time_start") if not df_lc.empty else df_lc
        if len(veh_events):
            veh_events = _classify_vehicle_events(df_veh, veh_events, lane_centers)
            classified.append(veh_events)
            for _, row in veh_events.iterrows():
                window = (df_veh[C.TIME] >= row["time_start"]) & (df_veh[C.TIME] <= row["time_end"])
                flag = C.IS_CHANGING_LANE if row["event_type"] == EVENT_LANE_CHANGE else C.IS_LATERAL_EXCURSION
                df_veh.loc[window, flag] = True
            lane_changes = veh_events[veh_events["event_type"] == EVENT_LANE_CHANGE]
        else:
            lane_changes = veh_events

        if len(lane_changes):
            crossovers = sorted(lane_changes["time_cross"])
            df_veh[C.LANE_FIXED] = _segment_lanes(
                df_veh[C.TIME].to_numpy(), df_veh[C.POS_LAT].to_numpy(dtype=float), crossovers, lane_centers
            )
        else:
            pct_10 = max(1, int(n_pts * 0.1))
            lat_start = df_veh[C.POS_LAT].iloc[:pct_10].median()
            lat_end = df_veh[C.POS_LAT].iloc[-pct_10:].median()

            l_start = get_closest_lane(lat_start, lane_centers)
            l_end = get_closest_lane(lat_end, lane_centers)

            if l_start != l_end:
                boundary = (lane_centers[l_start] + lane_centers[l_end]) / 2.0
                t_switch = None
                datums_sorted = df_veh.sort_values(by=C.TIME)
                # Compare the lane centres, not the lane IDs, to know on which
                # side of the boundary the target lane lies.
                if lane_centers[l_start] < lane_centers[l_end]:
                    cross_mask = datums_sorted[C.POS_LAT] >= boundary
                    if cross_mask.any():
                        t_switch = datums_sorted.loc[cross_mask, C.TIME].iloc[0]
                else:
                    cross_mask = datums_sorted[C.POS_LAT] <= boundary
                    if cross_mask.any():
                        t_switch = datums_sorted.loc[cross_mask, C.TIME].iloc[0]

                if t_switch is None:
                    t_switch = df_veh[C.TIME].iloc[n_pts // 2]

                df_veh.loc[df_veh[C.TIME] < t_switch, C.LANE_FIXED] = l_start
                df_veh.loc[df_veh[C.TIME] >= t_switch, C.LANE_FIXED] = l_end

                trans_mask = (df_veh[C.TIME] >= t_switch - pd.Timedelta(seconds=3)) & (
                    df_veh[C.TIME] <= t_switch + pd.Timedelta(seconds=3)
                )
                df_veh.loc[trans_mask, C.IS_CHANGING_LANE] = True
            else:
                median_lat = df_veh[C.POS_LAT].median()
                constant_lane = get_closest_lane(median_lat, lane_centers)
                df_veh[C.LANE_FIXED] = constant_lane

        df_list.append(df_veh)

    df_corrected = pd.concat(df_list)
    events = pd.concat(classified, ignore_index=True) if classified else df_lc.copy()
    if tz_info is not None:
        df_corrected[C.TIME] = df_corrected[C.TIME].dt.tz_localize(tz_info)
        for col in ("time_start", "time_lc", "time_end", "time_cross"):
            if col in events.columns:
                events[col] = pd.to_datetime(events[col]).dt.tz_localize(tz_info)
    return df_corrected, events, lane_centers


#: Margin [m] added to the sum of the half-lengths: two vehicles in one lane closer than this overlap.
OVERLAP_MARGIN_M = 1.0


def resolve_in_lane_conflicts(
    df: TrackFrame, lane_centers: Mapping[int, float], aux_lane_zones: Sequence[AuxLaneZone] | None = None
) -> TrackFrame:
    """Resolve space-time overlaps where two vehicles share the same lane position.

    Scans each time stamp (and ``recording``, if present) for pairs of vehicles assigned to the same lane whose
    longitudinal extents overlap (distance of the positions < sum of the half-lengths + 1 m; vehicles without
    ``length`` use ``conventions.DEFAULT_VEHICLE_LENGTH_M``). Each conflicting pair is reassigned to the lane pair
    (lower ``pos_lat`` to the lane with the lower centre) with the smallest total lateral distance to the lane
    centres.

    Before that, vehicles flagged as ``is_changing_lane`` at the very start or end of their observation are
    snapped to the laterally nearest lane centre over these edge segments.

    Lane validity: the auxiliary lane (0) is a candidate only for points whose ``pos_lon`` lies inside one of
    ``aux_lane_zones``; outside the zones neither the overlap reassignment nor the edge snapping can choose lane 0.
    The numbers of conflicts found and resolved are logged.

    Args:
        df: Trajectory samples with ``id``, ``datum``, ``pos_lon``, ``pos_lat``, ``lane_fixed`` and
            ``is_changing_lane``; ``length`` [m] and ``recording`` are used if present.
        lane_centers: Lane ID -> median lateral position [m] (from ``apply_lane_correction``).
        aux_lane_zones: ``AuxLaneZone`` intervals (``pos_lon`` [m]) in which lane 0 may be assigned; None for none
            (lane 0 is never chosen where other lanes exist).

    Returns:
        A copy of ``df`` sorted by time and ``pos_lon`` with ``lane_fixed`` updated and the boolean column
        ``lane_conflict_resolved``, True on every row whose ``lane_fixed`` this function changed (edge snapping and
        overlap reassignment), so that such rows can be filtered downstream.
    """
    df = df.sort_values(by=[C.TIME, C.POS_LON]).copy()
    lane_before = df[C.LANE_FIXED].to_numpy().copy()

    _snap_edge_segments(df, lane_centers, aux_lane_zones)
    overlaps = _resolve_overlaps(df, lane_centers, aux_lane_zones)

    df[C.LANE_FIXED] = overlaps.lane_fixed
    df[C.LANE_CONFLICT_RESOLVED] = df[C.LANE_FIXED].to_numpy() != lane_before
    logger.info(f"Overlaps checked: {overlaps.conflicts} conflicts found.")
    logger.info(f"Overlaps resolved: {overlaps.resolved} lane assignments updated.")
    return df


def _valid_lane_centers(
    pos_lon: float, lane_centers: Mapping[int, float], aux_lane_zones: Sequence[AuxLaneZone] | None
) -> Mapping[int, float]:
    """Return the lane centres a point at ``pos_lon`` [m] may be assigned to: lane 0 only inside an aux-lane zone."""
    if C.AUX_LANE not in lane_centers:
        return lane_centers
    if any(zone.contains(pos_lon) for zone in (aux_lane_zones or [])):
        return lane_centers
    valid = {lane: center for lane, center in lane_centers.items() if lane != C.AUX_LANE}
    return valid or lane_centers


def _leading_run_length(flags: npt.NDArray[Any]) -> int:
    """Return the number of consecutive True values at the start of ``flags``."""
    n = 0
    while n < len(flags) and flags[n]:
        n += 1
    return n


def _snap_edge_segments(
    df: TrackFrame, lane_centers: Mapping[int, float], aux_lane_zones: Sequence[AuxLaneZone] | None
) -> None:
    """Set ``lane_fixed`` of the lane-changing samples at the start and end of each track to the nearest valid lane.

    Args:
        df: Samples sorted by time and ``pos_lon``; ``lane_fixed`` is changed in place.
        lane_centers: Lane ID -> lateral centre [m].
        aux_lane_zones: ``AuxLaneZone`` intervals in which lane 0 is valid; None for none.
    """
    for _, df_veh in df.groupby(C.ID):
        if len(df_veh) == 0:
            continue
        is_changing: npt.NDArray[Any] = df_veh[C.IS_CHANGING_LANE].values  # type: ignore[assignment]  # pandas-stubs: .values
        pos_lat = df_veh[C.POS_LAT].values
        pos_lon = df_veh[C.POS_LON].values
        locs = df_veh.index

        for i in range(_leading_run_length(is_changing)):
            closest = get_closest_lane(pos_lat[i], _valid_lane_centers(pos_lon[i], lane_centers, aux_lane_zones))
            df.at[locs[i], C.LANE_FIXED] = closest
        for i in range(1, _leading_run_length(is_changing[::-1]) + 1):
            closest = get_closest_lane(pos_lat[-i], _valid_lane_centers(pos_lon[-i], lane_centers, aux_lane_zones))
            df.at[locs[-i], C.LANE_FIXED] = closest


@dataclass
class _Overlaps:
    """Sample arrays of the overlap scan, the lanes it updates and its counters.

    Attributes:
        lane_fixed: Lane per sample (updated by the scan).
        pos_lon: Longitudinal position per sample [m].
        pos_lat: Lateral position per sample [m].
        length: Vehicle length per sample [m].
        conflicts: Overlapping pairs found.
        resolved: Pairs whose lanes were changed.
    """

    lane_fixed: npt.NDArray[Any]
    pos_lon: npt.NDArray[Any]
    pos_lat: npt.NDArray[Any]
    length: FloatArray
    conflicts: int = 0
    resolved: int = 0


def _resolve_overlaps(
    df: TrackFrame, lane_centers: Mapping[int, float], aux_lane_zones: Sequence[AuxLaneZone] | None
) -> _Overlaps:
    """Scan every time stamp and lane for overlapping vehicles and reassign each overlapping pair.

    Args:
        df: Samples sorted by time and ``pos_lon`` (after the edge snapping); not changed.
        lane_centers: Lane ID -> lateral centre [m].
        aux_lane_zones: ``AuxLaneZone`` intervals in which lane 0 is valid; None for none.

    Returns:
        The scan state: the updated lanes (``lane_fixed``, row order of ``df``) and the counts of conflicts found and
        resolved.
    """
    # Group by (datum, recording) if recording column is present to avoid
    # cross-recording false conflict detection when multiple recordings share timestamps.
    group_keys = [C.TIME, "recording"] if "recording" in df.columns else [C.TIME]
    grouped = df.groupby(group_keys)
    length = (
        df[C.LENGTH].to_numpy(dtype=float) if C.LENGTH in df.columns else np.full(len(df), C.DEFAULT_VEHICLE_LENGTH_M)
    )
    overlaps = _Overlaps(
        lane_fixed=df[C.LANE_FIXED].values.copy(),  # type: ignore[arg-type]  # pandas-stubs: .values
        pos_lon=df[C.POS_LON].values,  # type: ignore[arg-type]  # pandas-stubs: .values
        pos_lat=df[C.POS_LAT].values,  # type: ignore[arg-type]  # pandas-stubs: .values
        length=length,
    )

    indices_dict: dict[Any, npt.NDArray[np.intp]] = grouped.indices  # type: ignore[assignment]  # pandas-stubs: indices values typed as Index | ndarray | list
    for idxs in indices_dict.values():
        if len(idxs) <= 1:
            continue
        lanes = overlaps.lane_fixed[idxs]  # lane membership as at the start of this time stamp
        for lane in lane_centers.keys():
            lane_idxs = idxs[lanes == lane]
            if len(lane_idxs) <= 1:
                continue
            lane_idxs_sorted = lane_idxs[np.argsort(overlaps.pos_lon[lane_idxs])]
            _resolve_lane_overlaps(lane_idxs_sorted, overlaps, lane_centers, aux_lane_zones)
    return overlaps


def _resolve_lane_overlaps(
    lane_idxs_sorted: npt.NDArray[np.intp],
    overlaps: _Overlaps,
    lane_centers: Mapping[int, float],
    aux_lane_zones: Sequence[AuxLaneZone] | None,
) -> None:
    """Walk the vehicles of one lane and time stamp in ``pos_lon`` order and reassign each overlapping neighbour pair.

    An overlapping pair is reassigned and both vehicles are skipped; otherwise the walk moves on by one vehicle.

    Args:
        lane_idxs_sorted: Row positions of the vehicles in the lane, sorted by ``pos_lon``.
        overlaps: Scan state; ``lane_fixed`` and the counters are updated in place.
        lane_centers: Lane ID -> lateral centre [m].
        aux_lane_zones: ``AuxLaneZone`` intervals in which lane 0 is valid; None for none.
    """
    i = 0
    while i < len(lane_idxs_sorted) - 1:
        idx_a = lane_idxs_sorted[i]
        idx_b = lane_idxs_sorted[i + 1]
        lon_a = overlaps.pos_lon[idx_a]
        lon_b = overlaps.pos_lon[idx_b]
        len_a = overlaps.length[idx_a]
        len_b = overlaps.length[idx_b]
        if abs(lon_a - lon_b) < (len_a + len_b) / 2 + OVERLAP_MARGIN_M:
            overlaps.conflicts += 1
            _reassign_pair(idx_a, idx_b, overlaps, lane_centers, aux_lane_zones)
            i += 2
        else:
            i += 1


def _reassign_pair(
    idx_a: int,
    idx_b: int,
    overlaps: _Overlaps,
    lane_centers: Mapping[int, float],
    aux_lane_zones: Sequence[AuxLaneZone] | None,
) -> None:
    """Give an overlapping pair the valid lane pair with the smallest total lateral distance to the lane centres.

    The vehicle with the lower / higher ``pos_lat`` gets the lane with the lower / higher centre. With fewer than two
    valid lanes the pair is left as it is.

    Args:
        idx_a: Row position of the first vehicle.
        idx_b: Row position of the second vehicle.
        overlaps: Scan state; ``lane_fixed`` and ``resolved`` are updated in place.
        lane_centers: Lane ID -> lateral centre [m].
        aux_lane_zones: ``AuxLaneZone`` intervals in which lane 0 is valid; None for none.
    """
    lat_a = overlaps.pos_lat[idx_a]
    lat_b = overlaps.pos_lat[idx_b]
    if lat_a > lat_b:
        idx_low, idx_high = idx_b, idx_a
        lat_low, lat_high = lat_b, lat_a
    else:
        idx_low, idx_high = idx_a, idx_b
        lat_low, lat_high = lat_a, lat_b

    low_lanes = _valid_lane_centers(overlaps.pos_lon[idx_low], lane_centers, aux_lane_zones)
    high_lanes = _valid_lane_centers(overlaps.pos_lon[idx_high], lane_centers, aux_lane_zones)
    best_pair = _best_lane_pair(lat_low, lat_high, low_lanes, high_lanes, lane_centers)
    if best_pair is None:
        return
    new_low, new_high = best_pair
    if overlaps.lane_fixed[idx_low] != new_low or overlaps.lane_fixed[idx_high] != new_high:
        overlaps.lane_fixed[idx_low] = new_low
        overlaps.lane_fixed[idx_high] = new_high
        overlaps.resolved += 1


def _best_lane_pair(
    lat_low: float,
    lat_high: float,
    low_lanes: Mapping[int, float],
    high_lanes: Mapping[int, float],
    lane_centers: Mapping[int, float],
) -> tuple[int, int] | None:
    """Return the lane pair ``(low, high)`` with ``centre(low) < centre(high)`` closest to the two positions.

    Args:
        lat_low: Lateral position of the lower vehicle [m].
        lat_high: Lateral position of the higher vehicle [m].
        low_lanes: Lanes valid for the lower vehicle.
        high_lanes: Lanes valid for the higher vehicle.
        lane_centers: Lane ID -> lateral centre [m].

    Returns:
        The pair with the smallest ``|lat_low - centre(low)| + |lat_high - centre(high)|`` (the first one on ties), or
        None if no pair puts the lower vehicle in the lane with the lower centre.
    """
    best_pair = None
    min_cost = float("inf")
    for L1 in low_lanes:
        for L2 in high_lanes:
            if lane_centers[L1] < lane_centers[L2]:
                cost = abs(lat_low - lane_centers[L1]) + abs(lat_high - lane_centers[L2])
                if cost < min_cost:
                    min_cost = cost
                    best_pair = (L1, L2)
    return best_pair


infer_lane_axis_sign = estimate_lane_axis_sign  # alias for code that predates the rename; not public
