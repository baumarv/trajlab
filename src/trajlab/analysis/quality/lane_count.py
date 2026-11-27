# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Check before a run: does the lateral occupancy show more lanes than the site configuration has?

The lane tracking of the pipeline (``docs/pipeline/06_lane_geometry.md``) fits at most ``n_main_lanes`` lanes, plus
the auxiliary lane inside the configured zones. Where the road has an auxiliary, weaving or ramp lane that no zone
covers, the fit merges two lanes or invents one, and the lane tracking can carry that error far downstream. This
check counts the lanes seen in the data per section of the road and names the sections where the data show more
lanes than are configured, so that a zone can be added before the run.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from trajlab import conventions as C
from trajlab.config import LanesConfig
from trajlab.road_layout import LaneLayout, lanes_at

__all__ = [
    "LANE_PEAK_BIN_M",
    "LANE_PEAK_MIN_DISTANCE_M",
    "LANE_PEAK_PROMINENCE",
    "LANE_SPACING_M",
    "detect_unconfigured_lanes",
]

#: Bin width of the lateral histogram [m]: about 1 ft, which separates the lane peaks of I-24 MOTION (lanes
#: 3.2-3.9 m wide) in lateral profiles per 0.1 mi.
LANE_PEAK_BIN_M = 0.3
#: Smallest distance between two lane peaks [m]: about 60 % of a 3.5 m lane, so that one lane with a skewed
#: profile (vehicles drifting to one side) gives one peak.
LANE_PEAK_MIN_DISTANCE_M = 2.1
#: Prominence of a lane peak relative to the highest peak of the section: an auxiliary lane carries a few per cent
#: of the traffic of a main lane, so its peak is low; 3 % keeps it and drops the noise between lanes.
LANE_PEAK_PROMINENCE = 0.03
#: Range of the distance between two neighbouring lane peaks [m]: 0.75-1.6 of a 3.5 m lane. Two peaks closer than
#: that are one lane seen at two lateral positions (two camera views of a hand-over that disagree, a drift of the
#: lateral position); a peak farther away is a roadway beside the carriageway (a ramp before its gore), not a lane.
LANE_SPACING_M = (2.6, 5.6)


def detect_unconfigured_lanes(
    df: pd.DataFrame,
    layout: LaneLayout | LanesConfig,
    *,
    section_m: float = 200.0,
    min_points: int = 2000,
    mile_col: str | None = None,
) -> pd.DataFrame:
    """Count the lanes in the lateral occupancy per section and warn where there are more than configured.

    Per section of ``section_m`` along ``pos_lon``, the lane peaks are the peaks of the histogram of ``pos_lat``
    (bins of ``LANE_PEAK_BIN_M``, smoothed over three bins; peaks at least ``LANE_PEAK_MIN_DISTANCE_M`` apart and
    with a prominence of at least ``LANE_PEAK_PROMINENCE`` of the highest one). The lanes seen are the longest chain
    of neighbouring peaks whose distances lie in ``LANE_SPACING_M``: the count follows the lanes wherever they lie
    laterally, so a drift or a lateral shift of the positions neither adds nor removes a lane. The configured lanes
    are the main lanes there (``n_main_lanes`` or a lane-count zone) plus one where an auxiliary-lane zone overlaps
    the section.
    Use the raw positions of one direction (a reader's output, before the run), over a window long enough to fill
    every lane (a few minutes of free flow).

    The count is a check, not a measurement: a ramp roadway still in view beside its auxiliary lane, or a wide
    shoulder used by stopped vehicles, adds a peak. Each warning names a place to look at, not a missing zone.

    Args:
        df: Positions of one direction with ``pos_lon`` and ``pos_lat`` [m] (e.g. a ``RawFrame``).
        layout: The lane layout of the run: a ``LaneLayout`` or the ``lanes`` section of the configuration.
        section_m: Length of a section [m].
        min_points: Sections with fewer positions are not checked.
        mile_col: Column with mile markers (e.g. ``"mm"`` of ``read_i24motion``); the table and the warning then
            give the sections in miles as well.

    Returns:
        One row per section with at least ``min_points`` positions: ``lon_start``, ``lon_end`` [m], ``mm_start``,
        ``mm_end`` [mi] (with ``mile_col``: the range of the column in the section), ``n_points``,
        ``n_lanes_observed``, ``n_lanes_configured``, ``lane_positions_m`` (all peaks, ``pos_lat`` [m], text) and
        ``excess`` (``n_lanes_observed > n_lanes_configured``).

    Warns:
        UserWarning: Once, listing the sections with ``excess``, if there are any.
    """
    section = np.floor(df[C.POS_LON].to_numpy(dtype=float) / section_m).astype(np.int64)
    lat = df[C.POS_LAT].to_numpy(dtype=float)
    miles = df[mile_col].to_numpy(dtype=float) if mile_col is not None else None
    rows = []
    for k in np.unique(section):
        sel = section == k
        if sel.sum() < min_points:
            continue
        lon_start, lon_end = k * section_m, (k + 1) * section_m
        peaks = _lane_peaks(lat[sel])
        row: dict[str, Any] = {"lon_start": lon_start, "lon_end": lon_end}  # Any: floats, ints, text, a flag
        if miles is not None:
            row["mm_start"], row["mm_end"] = float(np.nanmin(miles[sel])), float(np.nanmax(miles[sel]))
        row |= {
            "n_points": int(sel.sum()),
            "n_lanes_observed": _lane_chain(peaks),
            "n_lanes_configured": _configured_lanes(layout, lon_start, lon_end),
            "lane_positions_m": " ".join(f"{p:.1f}" for p in peaks),
        }
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["excess"] = table["n_lanes_observed"] > table["n_lanes_configured"]
    if table["excess"].any():
        warnings.warn(_excess_message(table[table["excess"]], mile_col is not None), UserWarning, stacklevel=2)
    return table


def _lane_peaks(lat: np.ndarray) -> np.ndarray:
    """Return the lateral positions [m] of the lane peaks of one section."""
    lat = lat[np.isfinite(lat)]
    edges = np.arange(lat.min() - LANE_PEAK_BIN_M, lat.max() + 2 * LANE_PEAK_BIN_M, LANE_PEAK_BIN_M)
    counts, edges = np.histogram(lat, bins=edges)
    smooth = np.convolve(counts, np.ones(3) / 3.0, mode="same")
    distance = max(1, int(round(LANE_PEAK_MIN_DISTANCE_M / LANE_PEAK_BIN_M)))
    peaks, _ = find_peaks(smooth, prominence=LANE_PEAK_PROMINENCE * smooth.max(), distance=distance)
    centres: np.ndarray = edges[peaks] + LANE_PEAK_BIN_M / 2.0
    return centres


def _lane_chain(peaks: np.ndarray) -> int:
    """Return the length of the longest chain of neighbouring peaks with lane-like distances (``LANE_SPACING_M``)."""
    if len(peaks) == 0:
        return 0
    lane_like = (np.diff(peaks) >= LANE_SPACING_M[0]) & (np.diff(peaks) <= LANE_SPACING_M[1])
    longest = current = 1
    for ok in lane_like:
        current = current + 1 if ok else 1
        longest = max(longest, current)
    return longest


def _configured_lanes(layout: LaneLayout | LanesConfig, lon_start: float, lon_end: float) -> int:
    """Return the most lanes configured anywhere in ``[lon_start, lon_end)``: main lanes plus an auxiliary lane."""
    probe = np.linspace(lon_start, lon_end, 9)
    main = int(np.max(lanes_at(probe, layout.n_main_lanes, layout.lane_count_zones)))
    aux = any(zone.lon_start < lon_end and zone.lon_end > lon_start for zone in layout.auxiliary_lane_zones)
    return main + int(aux)


def _excess_message(excess: pd.DataFrame, in_miles: bool) -> str:
    """Return the warning text naming the sections with more lanes than configured."""
    if in_miles:
        places = [f"MM {r.mm_start:.2f}-{r.mm_end:.2f}" for r in excess.itertuples()]
    else:
        places = [f"pos_lon {r.lon_start:.0f}-{r.lon_end:.0f} m" for r in excess.itertuples()]
    return (
        f"the data show more lanes than configured in {len(excess)} section(s): {', '.join(places)}. Add an "
        "auxiliary-lane zone (site file, lanes.auxiliary_lane_zones) or a lane-count zone there before the run, or "
        "check that the extra lane is a ramp roadway outside the carriageway."
    )
