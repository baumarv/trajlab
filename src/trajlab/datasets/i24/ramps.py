# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION ramps in a ramp-aligned frame: the ramp line from the data, the gore, and the projected positions.

The provider maps every detection to roadway coordinates of the main carriageway (``x`` along, ``y`` across its
reference line; Gloudemans et al. 2023). On a ramp that curves away from, or towards, the carriageway, ``pos_lat``
therefore grows sideways with the ramp's own geometry and with the mapping of each camera: in ``(pos_lon, pos_lat)``
the ramp is a curve, not a lane parallel to lane 1, and the lateral gates and lanes of the main carriageway do not
apply to it.

Main functions:

* ``estimate_i24motion_ramp_line``: the ramp line ``d_ramp(s)`` of one zone, traced through the densest band of the
  positions right of lane 1, and the gores where it meets the centre of the auxiliary lane;
* ``project_i24motion_ramp``: every ramp-side position projected onto the line: arc length to the gore and signed
  offset; on the ramp part of the line (before the entry gore, after the exit gore) the positions are given one
  continuous ``pos_lon`` (the gore's ``pos_lon`` minus / plus the arc length along the line) and a ``pos_lat`` of the
  auxiliary-lane centre plus the offset, blended into the provider's ``pos_lat`` over the last metres before the
  gore, so that a merging vehicle keeps one continuous longitudinal and lateral coordinate from the ramp into lane 1.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from trajlab import conventions as C

__all__ = [
    "RAMP_BIN_M",
    "RAMP_MIN_FRAGMENTS",
    "RampLine",
    "estimate_i24motion_ramp_line",
    "project_i24motion_ramp",
]

#: Longitudinal bin of the ramp line [m].
RAMP_BIN_M = 5.0
#: Lateral histogram step [m] and its smoothing (bins) for the bands of a bin.
RAMP_HIST_STEP_M, RAMP_HIST_SMOOTH = 0.25, 5
#: A bin takes part in the line with at least this many fragments right of lane 1; a band is a peak of at least
#: this share of them. Each fragment weighs one per bin, so that a stopped or slow detection, with many positions in
#: one bin, does not outweigh the moving ramp traffic.
RAMP_MIN_FRAGMENTS, RAMP_MIN_PEAK_SHARE = 8, 0.1
#: Running median of the traced bands [bins].
RAMP_SMOOTH_BINS = 5
#: Largest change of the line between neighbouring bins [m]: the steepest ramp in the 2022-11-22 data rises about
#: 10 m over 60 m (0.8 m per 5-m bin).
RAMP_MAX_STEP_M = 1.5
#: The line ends after this many bins without a band.
RAMP_MAX_MISSING_BINS = 10
#: Lateral range searched right of lane 1 [m] (the ramp roadway lies up to about 15 m right of lane 1 in the view).
RAMP_SEARCH_M = 18.0
#: The line has reached the auxiliary lane (gore) where it is within this distance [m] of the lane's centre.
GORE_JOIN_M = 0.5
#: Over this distance [m] before the gore, the frame's lateral coordinate is blended into the provider's.
BLEND_M = 20.0
#: Resolution [m] of the line for the projection; the line is extended by EXTEND_M beyond the traced extent along
#: the slope fitted to its last END_SLOPE_M, at most END_SLOPE_MAX (a ramp leaving the view diverges at about 0.2).
LINE_STEP_M, EXTEND_M, END_SLOPE_M, END_SLOPE_MAX = 1.0, 100.0, 30.0, 0.3


class RampLine:
    """The ramp line of one zone: ``d_ramp(s)``, its arc length, the auxiliary-lane centre and the gores.

    Attributes:
        line: One row per bin: ``lon`` [m], ``d`` [m] (smoothed), ``observed`` (a band was found), ``n`` (fragments
            right of lane 1), ``aux_centre`` [m] (lane-1 centre minus one lane width, of the table).
        gore_in: ``pos_lon`` [m] where the line reaches the auxiliary lane coming from the on-ramp, NaN if the zone
            has no entry or the line does not reach it in the view.
        gore_out: ``pos_lon`` [m] where it leaves the auxiliary lane to the off-ramp, NaN likewise.

    Args:
        line: The bins of the traced line, as the attribute.
        gore_in: The entry gore [m], as the attribute.
        gore_out: The exit gore [m], as the attribute.
    """  # noqa: DOC602, DOC603 (instance attributes, set in __init__; pydoclint checks class-level ones only)

    def __init__(self, line: pd.DataFrame, gore_in: float, gore_out: float) -> None:
        self.line, self.gore_in, self.gore_out = line, gore_in, gore_out
        seen = line[line["observed"]]
        s = np.arange(seen["lon"].min() - EXTEND_M, seen["lon"].max() + EXTEND_M + LINE_STEP_M / 2, LINE_STEP_M)
        d = np.interp(s, seen["lon"], seen["d"])
        # beyond the traced extent, the line goes on along the slope of its last END_SLOPE_M (positions of a ramp
        # vehicle there are mapped as well, so that its track has no step where the trace ends)
        for end, sign in ((seen["lon"].min(), -1.0), (seen["lon"].max(), 1.0)):
            last = seen[np.abs(seen["lon"] - end) <= END_SLOPE_M]
            slope = np.polyfit(last["lon"], last["d"], 1)[0] if len(last) >= 2 else 0.0
            slope = float(np.clip(slope, -END_SLOPE_MAX, END_SLOPE_MAX))
            beyond = sign * (s - end) > 0
            d[beyond] = np.interp(end, seen["lon"], seen["d"]) + slope * (s[beyond] - end)
        self.s, self.d = s, d
        self.arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(s), np.diff(d)))]
        self.angle = np.arctan2(np.gradient(d), np.gradient(s))

    def arc_at(self, lon: float) -> float:
        """Arc length [m] of the line at ``pos_lon``.

        Args:
            lon: ``pos_lon`` [m].

        Returns:
            Arc length [m] from the start of the line.
        """
        return float(np.interp(lon, self.s, self.arc))


def _bands(lat: np.ndarray, weight: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Peaks of the smoothed, weighted histogram of ``lat`` in ``[lo, hi]``: positions and heights."""
    edges = np.arange(lo, hi + RAMP_HIST_STEP_M, RAMP_HIST_STEP_M)
    h, _ = np.histogram(lat, bins=edges, weights=weight)
    h = np.convolve(h, np.ones(RAMP_HIST_SMOOTH) / RAMP_HIST_SMOOTH, mode="same")
    peak = (h[1:-1] >= h[:-2]) & (h[1:-1] > h[2:]) & (h[1:-1] >= RAMP_MIN_PEAK_SHARE * weight.sum() / RAMP_HIST_SMOOTH)
    k = np.flatnonzero(peak) + 1
    return (edges[k] + edges[k + 1]) / 2, h[k]


def _lane_one(lon: np.ndarray, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Lane-1 centre and lane width [m] of the table at ``lon``."""
    centre = table.pivot(index="lon", columns="lane", values="centre_m")
    c1 = np.interp(lon, centre.index, centre[1])
    c4 = np.interp(lon, centre.index, centre[4])
    return c1, (c4 - c1) / 3.0


def estimate_i24motion_ramp_line(
    positions: pd.DataFrame, table: pd.DataFrame, lon_range: tuple[float, float], *, enters: bool, leaves: bool
) -> RampLine:
    """Trace the ramp line of one zone through the densest band of the positions right of lane 1.

    Per ``RAMP_BIN_M`` bin, the bands are the peaks of the histogram of ``pos_lat`` right of lane 1 (more than half a
    lane width right of its centre), each fragment weighing one. The trace starts in the bin with the most fragments
    there, at its highest band,
    and goes up- and downstream to the band nearest to the previous one, at most ``RAMP_MAX_STEP_M`` per bin away;
    it ends after ``RAMP_MAX_MISSING_BINS`` bins without a band. A second, parallel band (another camera's mapping of
    the same ramp) is not followed. The line is the running median over ``RAMP_SMOOTH_BINS`` of the traced bands.

    Args:
        positions: Corrected positions of one direction (``id``, ``pos_lon``, ``pos_lat``) around the zone.
        table: Fixed lateral table of the window (``read_i24motion_table``), for lane 1 and the lane width.
        lon_range: ``pos_lon`` range [m] in which the line is traced (the zone and a margin).
        enters: The zone has an on-ramp (an entry gore is looked for).
        leaves: The zone has an off-ramp (an exit gore is looked for).

    Returns:
        The ramp line.

    Raises:
        ValueError: If no bin in ``lon_range`` has ``RAMP_MIN_FRAGMENTS`` fragments right of lane 1.
    """
    lon = positions[C.POS_LON].to_numpy(dtype=float)
    lat = positions[C.POS_LAT].to_numpy(dtype=float)
    c1, w = _lane_one(lon, table)
    side = (lat < c1 - 0.5 * w) & (lat > c1 - 0.5 * w - RAMP_SEARCH_M) & (lon >= lon_range[0]) & (lon <= lon_range[1])
    edges = np.arange(lon_range[0], lon_range[1] + RAMP_BIN_M, RAMP_BIN_M)
    centres = (edges[:-1] + edges[1:]) / 2
    points = pd.DataFrame({"bin": np.digitize(lon[side], edges) - 1, "id": positions[C.ID].to_numpy()[side],
                           "lat": lat[side]})  # fmt: skip
    points = points[points["bin"].between(0, len(centres) - 1)]
    points["weight"] = 1.0 / points.groupby(["bin", "id"])["lat"].transform("size")
    count = points.groupby("bin")["id"].nunique().reindex(range(len(centres)), fill_value=0).to_numpy()
    if count.max() < RAMP_MIN_FRAGMENTS:
        raise ValueError(f"no ramp-side fragments in {lon_range}: the zone's ramp is not in the view of this window")
    c1_bin, w_bin = _lane_one(centres, table)
    bands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    # the stubs type the group keys as any scalar; "bin" holds integers
    for b, part in cast("Iterable[tuple[int, pd.DataFrame]]", points.groupby("bin")):
        if count[b] >= RAMP_MIN_FRAGMENTS:
            top = c1_bin[b] - 0.5 * w_bin[b]
            bands[b] = _bands(part["lat"].to_numpy(), part["weight"].to_numpy(), top - RAMP_SEARCH_M, top)
    start = max(bands, key=lambda b: count[b] if len(bands[b][0]) else -1)
    traced = {start: float(bands[start][0][np.argmax(bands[start][1])])}
    for step in (1, -1):
        previous, missing, b = traced[start], 0, start + step
        while 0 <= b < len(centres) and missing < RAMP_MAX_MISSING_BINS:
            peaks = bands.get(b, (np.array([]), np.array([])))[0]
            near = peaks[np.abs(peaks - previous) <= RAMP_MAX_STEP_M * (missing + 1)] if len(peaks) else peaks
            if len(near):
                previous = float(near[np.argmin(np.abs(near - previous))])
                traced[b], missing = previous, 0
            else:
                missing += 1
            b += step
    order = sorted(traced)
    d = (
        pd.Series([traced[b] for b in order], index=order)
        .rolling(RAMP_SMOOTH_BINS, center=True, min_periods=1)
        .median()
    )
    line = pd.DataFrame({"lon": centres, "d": np.nan, "observed": False, "n": count, "aux_centre": c1_bin - w_bin})
    line.loc[order, "d"] = d.to_numpy()
    line.loc[order, "observed"] = True
    seen = line[line["observed"]]
    joined = (seen["d"] - seen["aux_centre"]).to_numpy() >= -GORE_JOIN_M
    gore_in = float(seen["lon"].to_numpy()[np.argmax(joined)]) if enters and joined.any() and not joined[0] else np.nan
    gore_out = (float(seen["lon"].to_numpy()[len(joined) - 1 - np.argmax(joined[::-1])])
                if leaves and joined.any() and not joined[-1] else np.nan)  # fmt: skip
    return RampLine(line, gore_in, gore_out)


def project_i24motion_ramp(positions: pd.DataFrame, ramp: RampLine, table: pd.DataFrame) -> pd.DataFrame:
    """Project the ramp-side positions onto the ramp line and give the ramp part of the line one continuous frame.

    Every position right of lane 1 within the traced extent of the line gets ``ramp_arc`` (arc length of its foot
    point [m]) and ``ramp_offset`` (signed distance to the line [m], positive towards the carriageway). Positions on
    the ramp part (before ``gore_in`` or after ``gore_out``) are mapped: ``pos_lon`` becomes the gore's ``pos_lon``
    minus (plus) the arc length between foot point and gore, ``pos_lat`` the auxiliary-lane centre plus the offset,
    blended linearly into the provider's ``pos_lat`` over ``BLEND_M`` before the gore. The values in the main
    carriageway's frame are kept in ``pos_lon_mainline_frame`` and ``pos_lat_mainline_frame``; ``ramp_frame`` marks the
    mapped positions.

    Args:
        positions: Corrected positions (``pos_lon``, ``pos_lat``) around the zone.
        ramp: Line of ``estimate_i24motion_ramp_line``.
        table: Fixed lateral table of the window.

    Returns:
        ``positions`` with the columns above (NaN / False where a position is not on the ramp side of the line).
    """
    out = positions.copy()
    lon = out[C.POS_LON].to_numpy(dtype=float)
    lat = out[C.POS_LAT].to_numpy(dtype=float)
    c1, w = _lane_one(lon, table)
    side = (lat < c1 - 0.5 * w) & (lon >= ramp.s[0]) & (lon <= ramp.s[-1])
    foot, arc, offset = _project_on_line(ramp, lon[side], lat[side])
    out["ramp_arc"], out["ramp_offset"] = np.nan, np.nan
    out.loc[side, "ramp_arc"], out.loc[side, "ramp_offset"] = arc, offset
    out["pos_lon_mainline_frame"], out["pos_lat_mainline_frame"] = lon, lat
    new_lon, new_lat, mapped = lon.copy(), lat.copy(), np.zeros(len(out), dtype=bool)
    for gore, sign in ((ramp.gore_in, -1.0), (ramp.gore_out, 1.0)):
        if not np.isfinite(gore):
            continue
        part = (foot < gore) if sign < 0 else (foot > gore)
        rows = np.flatnonzero(side)[part]
        frame_lon = gore + sign * np.abs(arc[part] - ramp.arc_at(gore))
        lane_one, width = _lane_one(frame_lon, table)
        aux = lane_one - width
        weight = np.clip(np.abs(gore - foot[part]) / BLEND_M, 0.0, 1.0)
        new_lon[rows] = frame_lon
        new_lat[rows] = (1.0 - weight) * lat[rows] + weight * (aux + offset[part])
        mapped[rows] = True
    out[C.POS_LON], out[C.POS_LAT], out["ramp_frame"] = new_lon, new_lat, mapped
    return out


def _project_on_line(ramp: RampLine, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return foot point ``pos_lon`` [m], arc length [m] and signed offset [m] of each position on the ramp line.

    The foot point lies on the nearer of the two line segments at the nearest node, so that arc length and foot point
    move continuously with the position (a nearest node alone moves in steps of the line resolution).
    """
    _, k = cKDTree(np.c_[ramp.s, ramp.d]).query(np.c_[lon, lat])
    best_dist = np.full(len(lon), np.inf)
    foot, arc, offset = np.empty(len(lon)), np.empty(len(lon)), np.empty(len(lon))
    for i0 in (np.maximum(k - 1, 0), np.minimum(k, len(ramp.s) - 2)):
        i1 = i0 + 1
        ds, dd = ramp.s[i1] - ramp.s[i0], ramp.d[i1] - ramp.d[i0]
        length = np.hypot(ds, dd)
        t = np.clip(((lon - ramp.s[i0]) * ds + (lat - ramp.d[i0]) * dd) / np.maximum(length**2, 1e-12), 0.0, 1.0)
        fs, fd = ramp.s[i0] + t * ds, ramp.d[i0] + t * dd
        dist = np.hypot(lon - fs, lat - fd)
        better = dist < best_dist
        best_dist = np.where(better, dist, best_dist)
        foot = np.where(better, fs, foot)
        arc = np.where(better, ramp.arc[i0] + t * length, arc)
        # positive towards the carriageway: the left normal of the line direction
        offset = np.where(better, (-(lon - fs) * dd + (lat - fd) * ds) / np.maximum(length, 1e-12), offset)
    return foot, arc, offset
