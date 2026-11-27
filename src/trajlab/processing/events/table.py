# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The lane-change event table of step 07: its road-end flag and its neighbour attributes.

``flag_near_road_end`` runs inside ``assign_lanes`` at the native frame rate; ``add_event_neighbors`` is the entry
function that adds the neighbor attributes of the output (after the surroundings, step 10).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.typing import EventFrame, TrackFrame


def flag_near_road_end(
    events: EventFrame | None, df: TrackFrame, buffer_m: float, road_length_m: float | None
) -> EventFrame | None:
    """Add ``near_road_end`` to the event table: crossing (or peak) within ``buffer_m`` of either road end.

    The position is the ``pos_lon`` of the vehicle at ``time_cross`` (lane changes) or ``time_lc``
    (excursions), nearest sample of the same vehicle.

    Args:
        events: Event table (``id``, ``time_lc``, optionally ``time_cross``); None or empty is returned as is.
        df: Samples with ``id``, ``datum`` and ``pos_lon`` [m].
        buffer_m: Distance [m] from either end of the road.
        road_length_m: Length of the road [m] (``pos_lon`` of its end); None (or 0) uses the largest ``pos_lon``.

    Returns:
        A copy of ``events`` with the boolean column ``near_road_end``.
    """
    if events is None or events.empty:
        return events
    events = events.copy()
    length = road_length_m if road_length_m else float(df[C.POS_LON].max())
    t_col = (
        events["time_cross"].where(events["time_cross"].notna(), events.get("time_lc"))
        if "time_cross" in events
        else events["time_lc"]
    )
    near = []
    by_id = {vid: g.sort_values(C.TIME) for vid, g in df[[C.ID, C.TIME, C.POS_LON]].groupby(C.ID)}
    for vid, t in zip(events[C.ID], t_col):
        g = by_id.get(vid)
        if g is None or pd.isna(t):
            near.append(False)
            continue
        times = g[C.TIME]
        t = pd.Timestamp(t)
        if times.dt.tz is not None and t.tzinfo is None:
            t = t.tz_localize(times.dt.tz)
        i = int(np.argmin(np.abs((times - t).dt.total_seconds().to_numpy())))
        s = float(g[C.POS_LON].iloc[i])
        near.append(bool(s < buffer_m or s > length - buffer_m))
    events[C.NEAR_ROAD_END] = near
    return events


#: Key of the lane-change event table in ``PipelineContext.artifacts``.
EVENTS_ARTIFACT = "lane_change_events"


#: Neighbour metrics copied into the event table.
_EVENT_METRICS = ("id", "rel_speed", "clearance", "headway")


def enrich_events_with_neighbours(events: EventFrame, df: TrackFrame, tolerance_s: float) -> EventFrame:
    """Add neighbour attributes from the (resampled) output to the event table.

    For every event the values are taken from the output row of the same
    vehicle at the grid time nearest to the event time, if that grid time is
    at most ``tolerance_s`` away (otherwise NaN):

    * at ``time_start``: the neighbours in the target lane (``*_left`` for a
      left manoeuvre, ``*_right`` for a right one) -> ``<metric>_front_start``,
      ``<metric>_rear_start``;
    * at ``time_lc``: the same-lane neighbours -> ``<metric>_front_lc``,
      ``<metric>_rear_lc``;
    * at ``time_end``: the same-lane neighbours -> ``<metric>_front_end``,
      ``<metric>_rear_end``.

    ``<metric>`` is ``id``, ``rel_speed`` (km/h), ``clearance`` (m) and
    ``headway`` (m).

    Args:
        events: Event table from Step 5 (``apply_lane_correction`` or the HMM).
        df: Output of Step 6 (one row per vehicle and grid time).
        tolerance_s: Maximum distance [s] between an event time and the grid time used (half a grid step in the
            pipeline).

    Returns:
        A copy of ``events`` with the neighbour columns filled in (unchanged copy if ``events`` is empty or ``df``
        has no neighbour columns).
    """
    events = events.copy()
    if events.empty or C.ID_FRONT not in df.columns:
        return events
    cols = [f"{m}_{p}" for m in _EVENT_METRICS for p in C.NEIGHBOUR_POSITIONS if f"{m}_{p}" in df.columns]
    lookup = pd.DataFrame(df[[C.ID, C.TIME] + cols]).sort_values(C.TIME)
    tolerance = pd.Timedelta(seconds=tolerance_s)

    def at(time_col: str) -> pd.DataFrame:
        """Look up the output row of each event's vehicle nearest in time to one event time.

        Args:
            time_col: Event time column (``time_start``, ``time_lc`` or ``time_end``).

        Returns:
            The neighbour columns of the nearest output row within ``tolerance_s`` (NaN beyond it), aligned with
            the index of ``events``.
        """
        left = events[[C.ID, time_col]].reset_index().rename(columns={time_col: C.TIME}).sort_values(C.TIME)
        left[C.TIME] = left[C.TIME].astype(lookup[C.TIME].dtype)
        merged = pd.merge_asof(left, lookup, on=C.TIME, by=C.ID, direction="nearest", tolerance=tolerance)
        return merged.set_index("index").reindex(events.index)

    start, lc, end = at("time_start"), at("time_lc"), at("time_end")
    side = np.where(events["lc_direction"] == C.LC_LEFT, "left", "right")
    for metric in _EVENT_METRICS:
        for pos in ("front", "rear"):
            left_vals = start.get(f"{metric}_{pos}_left")
            right_vals = start.get(f"{metric}_{pos}_right")
            if left_vals is not None and right_vals is not None:
                events[f"{metric}_{pos}_start"] = np.where(side == "left", left_vals, right_vals)
            if f"{metric}_{pos}" in lc.columns:
                events[f"{metric}_{pos}_lc"] = lc[f"{metric}_{pos}"].to_numpy()
                events[f"{metric}_{pos}_end"] = end[f"{metric}_{pos}"].to_numpy()
    return events


def add_event_neighbors(events: EventFrame, tracks: TrackFrame, *, tolerance_s: float | None = None) -> EventFrame:
    """Add the attributes of the surrounding vehicles at start, crossing and end to the lane-change event table.

    Entry function of the event table of page 07 of the pipeline steps 01-10
    (``docs/pipeline/07_lane_change_detection.md``), run after the surroundings of page 10. Requires the event table
    of ``assign_lanes`` (or ``detect_lane_changes``) and tracks with ``id``, ``datum`` and, for the attributes, the
    surroundings columns (``compute_surroundings``); adds ``<metric>_<front|rear>_<start|lc|end>`` for ``id``,
    ``rel_speed``, ``clearance`` [m] and ``headway`` [m] (see ``enrich_events_with_neighbours``).

    Example:
        >>> import trajlab
        >>> from trajlab.processing.events import add_event_neighbors
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> result = trajlab.run_pipeline_detailed(raw[raw["orientation"] > 0], ref_east)
        >>> events = add_event_neighbors(result.events, result.tracks, tolerance_s=0.05)

    Args:
        events: Event table (``id``, ``time_start``, ``time_lc``, ``time_end``, ``lc_direction``). Not modified.
        tracks: Samples with the surroundings columns.
        tolerance_s: Largest time difference [s] between an event time and the sample used; None uses half the
            median sampling interval of the tracks (half the output step on a resampled grid).

    Returns:
        The event table with the neighbor attributes; an empty or missing table, or empty tracks, unchanged.
    """
    if events is None or events.empty or tracks.empty:
        return events
    require_columns(tracks, (C.ID, C.TIME), "add_event_neighbors")
    if tolerance_s is None:
        dt = tracks.sort_values([C.ID, C.TIME]).groupby(C.ID)[C.TIME].diff().dt.total_seconds().median()
        tolerance_s = 0.5 * dt if pd.notna(dt) else 0.0
    return enrich_events_with_neighbours(events, tracks, tolerance_s)


__all__ = [
    "add_event_neighbors",
    "enrich_events_with_neighbours",
    "EVENTS_ARTIFACT",
    "flag_near_road_end",
]
