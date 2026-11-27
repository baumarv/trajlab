# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION interchanges: excerpts of the corridor around one auxiliary-lane zone, the ramp frame, detectors.

An *interchange zone* is an auxiliary-lane zone of the corridor site files ``i24_eb`` / ``i24_wb`` (on-ramp with its
acceleration lane, off-ramp with its deceleration lane, weaving lane). Main functions:

* ``read_i24motion_interchange_zones``: the zones of one direction with their ``pos_lon`` range and whether
  vehicles enter or leave there;
* ``compute_i24motion_excerpt``: the fragments that touch a zone plus a margin, prepared as the whole window
  (``run_i24motion_preparation`` with the table of the window's traffic state), clipped to the zone plus the margin;
* ``compute_i24motion_ramp_frame``: the ramp part of an excerpt mapped into the ramp-aligned frame
  (``trajlab.datasets.i24.ramps``);
* ``compute_i24motion_detector_count``: tracks crossing a virtual detector.

Lanes are those of ``compute_i24motion_point_lanes`` on the corrected positions: 1 = rightmost main lane, 0 = right of
lane 1 (auxiliary lane or ramp roadway), 5 = left of lane 4. The ramps of both directions lie on the right.

On the 2022-11-22 development windows an excerpt stitched on its own gave the same successor as the stitched whole
window for 99.2-100 % of the fragments that end in the zone in 11 of 12 cases (zone x window), and 94.7 % in the
twelfth: excerpts are a valid basis for the study of one interchange. Links whose tail or head lies within one gap
(about 150 m at free-flow speed) of the excerpt ends can differ, because a fragment that leaves the excerpt ends
there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.datasets.i24.lateral import estimate_i24motion_window_state, read_i24motion_reference_table
from trajlab.datasets.i24.preparation import compute_i24motion_point_lanes, run_i24motion_preparation
from trajlab.datasets.i24.ramps import RampLine, estimate_i24motion_ramp_line, project_i24motion_ramp
from trajlab.io.readers.i24_motion_day import compute_i24motion_mm, read_i24motion_zones

__all__ = [
    "ENTRY_KINDS",
    "EXIT_KINDS",
    "MARGIN_M",
    "RAMP_SEEN_M",
    "I24Excerpt",
    "compute_i24motion_detector_count",
    "compute_i24motion_excerpt",
    "compute_i24motion_ramp_frame",
    "read_i24motion_interchange_zones",
]

#: Default margin [m] around a zone: one camera section (about 100-200 m) on each side and room for detectors.
MARGIN_M = 400.0
#: Kinds of zone at which vehicles enter from a ramp, and at which they leave to one (``AuxLaneZone`` kinds).
ENTRY_KINDS = ("acceleration", "weaving", "on_ramp")
EXIT_KINDS = ("deceleration", "weaving")
#: The ramp line is traced over the zone plus this distance [m] at both ends: the ramp roadway is in view before the
#: zone of an on-ramp and after the zone of an off-ramp.
RAMP_SEEN_M = 100.0


@dataclass
class I24Excerpt:
    """Prepared positions around one interchange zone, with where they come from.

    Attributes:
        positions: Prepared positions (``run_i24motion_preparation``: ``id``, ``datum``, ``pos_lon``, ``pos_lat``,
            ``class``, ``length``, ``width``, ``in_window``, ``lane_pt``), clipped to the zone plus the margin.
        zone: The zone's row of ``read_i24motion_interchange_zones``.
        provenance: Window, traffic state, table, margin and counts of the excerpt.
        table: Lateral table of the window's traffic state.
        ramp: Ramp line of the zone, after ``compute_i24motion_ramp_frame``.
    """

    positions: pd.DataFrame
    zone: pd.Series
    provenance: dict[str, Any] = field(default_factory=dict)
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    ramp: RampLine | None = None


def read_i24motion_interchange_zones(direction: int) -> pd.DataFrame:
    """Return the interchange zones of one direction, with mile markers, ``pos_lon`` range and length.

    Args:
        direction: +1 (EB) or -1 (WB).

    Returns:
        ``read_i24motion_zones`` with ``direction`` (``"eb"`` / ``"wb"``), ``length_m`` [m] and ``enters`` /
        ``leaves`` (vehicles enter from, or leave to, a ramp in the zone).
    """
    zones = read_i24motion_zones(direction)
    zones["direction"] = "eb" if direction > 0 else "wb"
    zones["length_m"] = zones["lon_end"] - zones["lon_start"]
    zones["enters"] = zones["kind"].isin(ENTRY_KINDS)
    zones["leaves"] = zones["kind"].isin(EXIT_KINDS)
    return zones


def compute_i24motion_excerpt(raw: pd.DataFrame, zone: str, *, margin_m: float = MARGIN_M) -> I24Excerpt:
    """Cut the fragments around one zone out of a window and prepare them as the whole window.

    The traffic state, and with it the reference table, is that of the whole window
    (``estimate_i24motion_window_state``); the preparation works per fragment and per position, so the excerpt's
    positions are those of the prepared whole window.

    Args:
        raw: Window of one direction (``read_i24motion_window`` output).
        zone: Name of a zone of ``read_i24motion_interchange_zones``.
        margin_m: Margin around the zone [m].

    Returns:
        The excerpt.

    Raises:
        KeyError: If ``zone`` is not a zone of the window's direction.
    """
    direction = raw.attrs["direction"]
    zones = read_i24motion_interchange_zones(direction).set_index("name")
    if zone not in zones.index:
        raise KeyError(f"{zone!r} is not a zone of this direction; zones: {', '.join(zones.index)}")
    z = cast(pd.Series, zones.loc[zone])  # zone names are unique: one row, not a frame
    lo, hi = z["lon_start"] - margin_m, z["lon_end"] + margin_m
    state, median_kmh = estimate_i24motion_window_state(raw)
    touching = raw.loc[raw[C.POS_LON].between(lo, hi), C.ID].unique()
    part = raw[raw[C.ID].isin(touching)]
    part.attrs = raw.attrs
    table = read_i24motion_reference_table(direction, state)
    prepared = run_i24motion_preparation(part, table)
    clipped = prepared.positions[prepared.positions[C.POS_LON].between(lo, hi)].reset_index(drop=True)
    clipped.attrs = prepared.positions.attrs
    provenance = {
        "zone": zone,
        "kind": z["kind"],
        "direction": z["direction"],
        "lon_range_m": [float(lo), float(hi)],
        "mm_range": [float(compute_i24motion_mm(lo, direction)), float(compute_i24motion_mm(hi, direction))],
        "margin_m": margin_m,
        "window": raw.attrs.get("window"),
        "window_state": state,
        "window_median_kmh": median_kmh,
        "table": table.attrs.get("model"),
        "fragments": int(clipped[C.ID].nunique()),
        "positions": len(clipped),
        "preparation_counts": prepared.counts,
    }
    return I24Excerpt(positions=clipped, zone=z.rename(zone), provenance=provenance, table=table)


def compute_i24motion_ramp_frame(excerpt: I24Excerpt) -> I24Excerpt:
    """Trace the zone's ramp line and map the ramp part of an excerpt into the ramp-aligned frame.

    The line is traced over the zone plus ``RAMP_SEEN_M`` (``estimate_i24motion_ramp_line``); the positions are
    projected with ``project_i24motion_ramp`` and ``lane_pt`` is recomputed on the mapped positions: the ramp part
    becomes lane 0 with the auxiliary lane, and a merging vehicle reaches lane 1 without a lateral jump. On the
    2022-11-22 development windows the lateral spread of the ramp vehicles fell from p95 2-8 m to 0.8-2.9 m.

    Args:
        excerpt: ``compute_i24motion_excerpt`` output.

    Returns:
        The excerpt with the mapped positions (the frame's columns added), its ``ramp`` and the gores in the
        provenance.

    Raises:
        ValueError: If the zone's ramp is not in view in this window (raised by ``estimate_i24motion_ramp_line``).
    """  # noqa: DOC502
    z = excerpt.zone
    lon_range = (z["lon_start"] - RAMP_SEEN_M, z["lon_end"] + RAMP_SEEN_M)
    ramp = estimate_i24motion_ramp_line(
        excerpt.positions, excerpt.table, lon_range, enters=bool(z["enters"]), leaves=bool(z["leaves"])
    )
    mapped = project_i24motion_ramp(excerpt.positions, ramp, excerpt.table)
    mapped["lane_pt"] = compute_i24motion_point_lanes(mapped, excerpt.table)
    mapped.attrs = excerpt.positions.attrs
    direction = excerpt.positions.attrs["direction"]
    provenance = {
        **excerpt.provenance,
        "ramp_frame": "ramp line traced in the data, arc length to the gore, offset to the line",
        "gore_in_m": ramp.gore_in,
        "gore_out_m": ramp.gore_out,
        "gore_in_mm": float(compute_i24motion_mm(ramp.gore_in, direction)) if np.isfinite(ramp.gore_in) else None,
        "gore_out_mm": float(compute_i24motion_mm(ramp.gore_out, direction)) if np.isfinite(ramp.gore_out) else None,
        "ramp_line_extent_m": [float(ramp.s[0]), float(ramp.s[-1])],
    }
    return I24Excerpt(positions=mapped, zone=z, provenance=provenance, table=excerpt.table, ramp=ramp)


def compute_i24motion_detector_count(
    positions: pd.DataFrame,
    lon: float,
    lanes: tuple[int, ...],
    *,
    period: tuple[pd.Timestamp, pd.Timestamp],
    track: str = C.ID,
    max_gap_s: float = 5.0,
) -> int:
    """Count the tracks that cross a virtual detector at ``lon`` in one of ``lanes`` within ``period``.

    A track crosses where two of its consecutive positions, at most ``max_gap_s`` apart, lie on both sides of
    ``lon`` (a stitched vehicle crosses over a bridged gap, a fragment only where it has positions); its lane is that
    of the position before the crossing. Each track counts at most once, so that the overlap of two fragments of one
    vehicle at a link and the jitter of a position around ``lon`` count once.

    Args:
        positions: Positions with the column ``track``, ``datum``, ``pos_lon`` and ``lane_pt``.
        lon: Position of the detector [m].
        lanes: Lane labels the detector covers.
        period: Start and end (excluded) of the counting period.
        track: Column of the track id (``id`` for fragments, or a column with the stitched vehicle).
        max_gap_s: Longest time between two consecutive positions of a crossing [s].

    Returns:
        The number of crossing tracks.
    """
    d = positions.sort_values([track, C.TIME], kind="stable")
    s = d[C.POS_LON].to_numpy(dtype=float)
    t = d[C.TIME].to_numpy()
    k = d[track].to_numpy()
    same = k[1:] == k[:-1]
    dt = (t[1:] - t[:-1]) / np.timedelta64(1, "s")
    crosses = same & (dt <= max_gap_s) & (s[:-1] < lon) & (s[1:] >= lon)
    in_lane = np.isin(d["lane_pt"].to_numpy()[:-1], lanes)
    in_time = (t[1:] >= np.datetime64(period[0])) & (t[1:] < np.datetime64(period[1]))
    return int(pd.unique(k[:-1][crosses & in_lane & in_time]).size)
