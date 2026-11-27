# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION preparation before a run: filters, masks, duplicates, settling at the fragment ends.

Main function: ``run_i24motion_preparation``, the chain of one window in the order the steps depend on each other:

1. ``detect_i24motion_other_carriageway``: whole fragments on the other carriageway, then
   ``detect_i24motion_off_band``: single positions far outside the band of the main lanes;
2. lateral correction with a fixed table (``trajlab.datasets.i24.lateral``);
3. ``detect_i24motion_median_side``: corrected positions beyond the median-side edge of the main carriageway;
4. ``detect_i24motion_duplicates``: one vehicle seen twice (counted; removed only on request).

After the run: ``detect_i24motion_off_mainline`` (positions off the main carriageway: ramps, auxiliary lanes),
``compute_i24motion_edge_labels`` (lane labels of the settling at fragment ends) and
``detect_i24motion_off_coverage`` (road sections at the ends of the cameras' coverage).

Why (lateral profiles of INCEPTION v1.0, 2022-11-22, 10-min windows; ``docs/datasets/i24_motion.md``):

* Whole fragments of one direction lie on the other carriageway (their lateral position beyond the median line; 2 %
  of the eastbound positions at 07:30). The lane geometry puts a lane on them and merges two real lanes.
* The provider's fragments start and end at lateral positions of 38-40 m, at the median line, 0.5-1.0 lane widths
  beyond the band of the main lanes; a point filter of 1.5 lane widths keeps them, the median-side cut removes them.
* The provider's lateral positions settle at the ends of a fragment (camera entry and exit): they move about twice as
  fast in the first and last 1-2 s as in its middle.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.datasets.i24.lateral import (
    _MAIN_LANES,
    CENTRE_BIN_M,
    compute_i24motion_corrected_lateral,
    estimate_i24motion_lane_centres,
)
from trajlab.io.readers.i24_motion_day import read_i24motion_zones

__all__ = [
    "COVERAGE_MIN_SHARE",
    "DUPLICATE_MIN_OVERLAP",
    "EDGE_SETTLING_MIN_DURATION_S",
    "EDGE_SETTLING_S",
    "HANDOVER_ZONE_M",
    "I24Preparation",
    "LATERAL_PER_LONGITUDINAL_MAX",
    "MEDIAN_SIDE_MARGIN_LANES",
    "OFF_BAND_LANES",
    "OFF_MAINLINE_MARGIN_LANES",
    "RAMP_MASK_MARGIN_M",
    "STATE_BANDS",
    "compute_i24motion_edge_labels",
    "compute_i24motion_point_lanes",
    "compute_i24motion_traffic_state",
    "detect_i24motion_duplicates",
    "detect_i24motion_id_switch_suspects",
    "detect_i24motion_median_side",
    "detect_i24motion_off_band",
    "detect_i24motion_off_coverage",
    "detect_i24motion_off_mainline",
    "detect_i24motion_other_carriageway",
    "run_i24motion_preparation",
]

#: Settling at the ends of a fragment [s]: the provider's lateral positions move about twice as fast in the first
#: and last 1-2 s of a fragment as in its middle (median 0.30 vs 0.15 m/s, 2022-11-22), a measurement artefact.
EDGE_SETTLING_S = 2.0


#: Fragments shorter than this [s] keep their labels (no interior long enough to take the label from).
EDGE_SETTLING_MIN_DURATION_S = 6.0


#: Sections at the ends of the covered road with fewer positions than this share of the median section are outside
#: the cameras' coverage (``detect_i24motion_off_coverage``).
COVERAGE_MIN_SHARE = 0.25


#: Positions of a section are off the main carriageway beyond this many lane widths outside the outer main lanes
#: (lane centre +- 0.5 lane width is the lane itself): a margin of half a lane for the remaining lateral error, so
#: that no position of a main lane is cut.
OFF_MAINLINE_MARGIN_LANES = 1.0


#: Largest lateral range of a fragment per meter of its longitudinal travel: a lane change of 3.7 m takes at least
#: about 50 m at any speed above a crawl (ratio below 0.1); 0.3 leaves a margin of a factor of three.
LATERAL_PER_LONGITUDINAL_MAX = 0.3


#: Ramp masks: the auxiliary-lane zones of the site file widened by this length at both ends [m]. Inside a mask,
#: every position beyond the outer half of lane 1 is off the main carriageway (generous: rather leave a lane-1
#: position unassigned than assign a ramp vehicle to the main carriageway).
RAMP_MASK_MARGIN_M = 100.0


#: Positions farther than this many lane widths outside the band of the main lanes (lane-1 centre minus half a lane
#: to lane-4 centre plus half a lane) are removed outside the ramp masks: no vehicle of the main carriageway is there.
OFF_BAND_LANES = 1.5


#: On the median side the band ends this many lane widths beyond the outer edge of the outermost lane: the provider's
#: fragment starts and ends at d of about 38-40 m (2022-11-22, at the median line) lie 0.5-1.0 lane widths beyond it.
MEDIAN_SIDE_MARGIN_LANES = 0.5


#: Two fragments are duplicates if they overlap in time over at least this share of the shorter one, ...
DUPLICATE_MIN_OVERLAP = 0.8


#: ... with median |d difference| [m], median |x difference| [vehicle lengths], |length| and |width| differences [m]
#: at most these (the same vehicle seen twice: dimensions differ by about 0.15 / 0.05 m between two fragments of one
#: vehicle at the I-24 hand-overs).
DUPLICATE_MAX_DD_M, DUPLICATE_MAX_DX_LENGTHS, DUPLICATE_MAX_DLENGTH_M, DUPLICATE_MAX_DWIDTH_M = 0.5, 0.5, 0.6, 0.2


#: A place is at a hand-over within this distance [m] of a camera break (zone of the seam offsets).
HANDOVER_ZONE_M = 60.0


#: Traffic states by speed [m/s]: congested below 10, transition 10-18, free at 18 and above.
STATE_BANDS = ((-np.inf, 10.0, "congested"), (10.0, 18.0, "transition"), (18.0, np.inf, "free"))


#: Suspected ID switch: a jump of the dimensions within 1 s, or a lateral sweep over more than two lane widths
#: within 10 s.
SWITCH_DLENGTH_M, SWITCH_DWIDTH_M, SWITCH_DIM_WINDOW_S = 1.0, 0.3, 1.0


SWITCH_LANES, SWITCH_SWEEP_WINDOW_S = 2.0, 10.0


def compute_i24motion_traffic_state(speed: np.ndarray | float) -> np.ndarray:
    """Return the traffic state of speeds: congested below 10 m/s, transition 10-18 m/s, free above (``STATE_BANDS``).

    Args:
        speed: Speed(s) [m/s]; NaN counts as free.

    Returns:
        ``"congested"``, ``"transition"`` or ``"free"`` per speed (object array, at least 1-d).
    """
    v = np.atleast_1d(np.asarray(speed, dtype=float))
    out = np.full(v.shape, "free", dtype=object)
    for lo, hi, name in STATE_BANDS:
        out[(v >= lo) & (v < hi)] = name
    return out


def _band(lon: np.ndarray, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the smooth lane-1 and lane-4 centres and the lane width [m] of the table at ``lon``."""
    centre = table.pivot(index="lon", columns="lane", values="centre_m")
    s = centre.index.to_numpy()
    c1 = np.interp(lon, s, centre[1].to_numpy())
    c4 = np.interp(lon, s, centre[4].to_numpy())
    return c1, c4, (c4 - c1) / 3.0


def compute_i24motion_point_lanes(positions: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Return the lane of every position: the nearest smooth lane centre of the lateral table.

    Lanes from the right as in ``trajlab.conventions``: 1 = rightmost main lane, 0 = right of lane 1 (auxiliary lane
    or ramp roadway), 5 = left of lane 4. Use the corrected positions.

    Args:
        positions: Positions of one direction (``pos_lon``, ``pos_lat`` [m]).
        table: Lateral table (``estimate_i24motion_lateral_offsets`` or ``read_i24motion_table``).

    Returns:
        Lane per position (int8 array, 0-5).
    """
    lon = positions[C.POS_LON].to_numpy(dtype=float)
    c1, _, w = _band(lon, table)
    k = np.rint((positions[C.POS_LAT].to_numpy(dtype=float) - c1) / w) + 1
    lanes: np.ndarray = np.clip(k, 0, 5).astype(np.int8)
    return lanes


def detect_i24motion_off_band(raw: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Mark the single positions far outside the band of the main lanes, outside the ramp masks.

    The band runs from half a lane width right of the lane-1 centre to half a lane width left of the lane-4 centre
    of ``table``; a position more than ``OFF_BAND_LANES`` lane widths beyond it is off the band. Inside a ramp mask
    (an auxiliary-lane zone of the corridor site file widened by ``RAMP_MASK_MARGIN_M``) nothing is marked: the ramp
    roadway lies there.

    Args:
        raw: Positions of one direction before the lateral correction (``read_i24motion_window`` output).
        table: Lateral table of the window.

    Returns:
        Boolean array aligned with ``raw``: True for the positions off the band.
    """
    lon = raw[C.POS_LON].to_numpy(dtype=float)
    lat = raw[C.POS_LAT].to_numpy(dtype=float)
    c1, c4, w = _band(lon, table)
    beyond = np.maximum((c1 - 0.5 * w) - lat, lat - (c4 + 0.5 * w))
    zones = read_i24motion_zones(raw.attrs["direction"], x_origin_ft=raw.attrs["x_origin_ft"])
    in_mask = np.zeros(len(lon), dtype=bool)
    for start, end in zip(zones["lon_start"], zones["lon_end"]):
        in_mask |= (lon >= min(start, end) - RAMP_MASK_MARGIN_M) & (lon <= max(start, end) + RAMP_MASK_MARGIN_M)
    off: np.ndarray = (beyond > OFF_BAND_LANES * w) & ~in_mask
    return off


def detect_i24motion_median_side(positions: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Mark the corrected positions beyond the median-side edge of the main carriageway.

    A position lies beyond the edge if it is more than ``MEDIAN_SIDE_MARGIN_LANES`` lane widths left of the outer edge
    of lane 4 (its centre plus half a lane width). These positions are off the main carriageway; removed, they are no
    anchor of the stitching (a fragment then ends at its last position inside the band).

    Args:
        positions: Corrected positions of one direction.
        table: Lateral table used for the correction.

    Returns:
        Boolean array aligned with ``positions``: True beyond the median-side edge.
    """
    _, c4, w = _band(positions[C.POS_LON].to_numpy(dtype=float), table)
    beyond: np.ndarray = positions[C.POS_LAT].to_numpy(dtype=float) > c4 + (0.5 + MEDIAN_SIDE_MARGIN_LANES) * w
    return beyond


@dataclass
class I24Preparation:
    """Result of ``run_i24motion_preparation``.

    Attributes:
        positions: The prepared positions of one direction, corrected, without geometry, with ``pos_lat_provider``
            (uncorrected) and ``lane_pt`` (``compute_i24motion_point_lanes``); ``attrs`` of the input with
            ``lateral_model``.
        counts: Fragments and positions removed or found by each step.
        duplicates: The candidate pairs of ``detect_i24motion_duplicates`` (``duplicate`` marks the pairs).
    """

    positions: pd.DataFrame
    counts: dict[str, Any]
    duplicates: pd.DataFrame


def run_i24motion_preparation(
    raw: pd.DataFrame, table: pd.DataFrame, *, median_cut: bool = True, remove_duplicates: bool = False
) -> I24Preparation:
    """Prepare one window of one direction for the stitching and the run on the main carriageway.

    1. Whole fragments on the other carriageway (``detect_i24motion_other_carriageway``), then single positions far
       outside the band of the main lanes (``detect_i24motion_off_band``) are removed.
    2. The lateral error is subtracted with ``table`` (``compute_i24motion_corrected_lateral``).
    3. With ``median_cut``, the positions beyond the median-side edge are removed (``detect_i24motion_median_side``).
    4. Duplicates are found (``detect_i24motion_duplicates``); with ``remove_duplicates``, the shorter fragment of
       each pair is removed. On the 2022-11-22 calibration windows the removal changed precision and recall of the
       stitching only within noise (0-30 pairs per 10-min window), so they are kept by default.

    Args:
        raw: Window of one direction (``read_i24motion_window`` or ``read_i24motion_corridor`` output).
        table: Lateral table (``read_i24motion_reference_table`` or ``estimate_i24motion_lateral_offsets``).
        median_cut: Remove the positions beyond the median-side edge (step 3).
        remove_duplicates: Remove the shorter fragment of each duplicate pair (step 4).

    Returns:
        The prepared positions, the counts of every step and the duplicate pairs.
    """
    other = detect_i24motion_other_carriageway(raw).to_numpy()
    kept = raw[~other]
    off_band = detect_i24motion_off_band(kept, table)
    near_end = _near_fragment_end(kept, 2.0)
    kept2 = kept[~off_band]
    kept2.attrs = raw.attrs
    corrected = compute_i24motion_corrected_lateral(kept2, table)
    corrected = corrected.drop(columns=[C.GEOMETRY], errors="ignore")
    corrected = pd.DataFrame(corrected)
    median_side = np.zeros(len(corrected), dtype=bool)
    if median_cut:
        median_side = detect_i24motion_median_side(corrected, table)
        corrected = corrected[~median_side]
    corrected.attrs = {**raw.attrs, "lateral_model": table.attrs.get("model")}
    pairs = detect_i24motion_duplicates(corrected, np.asarray(table.attrs["handovers_lon"], dtype=float))
    drop = set(pairs.loc[pairs["duplicate"], "shorter"]) if len(pairs) else set()
    counts: dict[str, Any] = {
        "fragments": int(raw[C.ID].nunique()),
        "positions": len(raw),
        "fragments_other_carriageway": int(raw.loc[other, C.ID].nunique()),
        "positions_other_carriageway": int(other.sum()),
        "positions_off_band": int(off_band.sum()),
        "positions_off_band_within_2s_of_fragment_end": int((off_band & near_end).sum()),
        "fragments_with_off_band_positions": int(kept.loc[off_band, C.ID].nunique()),
        "positions_median_side": int(median_side.sum()),
        "duplicate_pairs": int(pairs["duplicate"].sum()) if len(pairs) else 0,
        "duplicate_fragments_removed": len(drop) if remove_duplicates else 0,
    }
    if len(pairs):
        dup = pairs[pairs["duplicate"]]
        # the stubs type the index entries as Hashable; a two-key groupby gives (place, state) tuples
        sizes = cast("Iterable[tuple[tuple[str, str], int]]", dup.groupby(["place", "state"]).size().items())
        for (place, state), n in sizes:
            counts[f"duplicates_{place}_{state}"] = int(n)
    if remove_duplicates and drop:
        corrected = corrected[~corrected[C.ID].isin(drop)]
    corrected = corrected.copy()
    corrected["lane_pt"] = compute_i24motion_point_lanes(corrected, table)
    corrected.attrs = {**raw.attrs, "lateral_model": table.attrs.get("model")}
    return I24Preparation(positions=corrected, counts=counts, duplicates=pairs)


def _near_fragment_end(df: pd.DataFrame, seconds: float) -> np.ndarray:
    """Return whether each position lies within ``seconds`` of the start or end of its fragment."""
    t = df.groupby(C.ID)[C.TIME]
    since = (df[C.TIME] - t.transform("min")).dt.total_seconds().to_numpy()
    to_end = (t.transform("max") - df[C.TIME]).dt.total_seconds().to_numpy()
    return (since < seconds) | (to_end < seconds)


def _fragment_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return per fragment: first / last time [s], median length and width [m], mean speed [m/s], median position."""
    t = (df[C.TIME] - df[C.TIME].min()).dt.total_seconds()
    g = df.assign(_t=t).groupby(C.ID)
    f = g.agg(t0=("_t", "min"), t1=("_t", "max"), x0=(C.POS_LON, "first"), x1=(C.POS_LON, "last"),
              lon=(C.POS_LON, "median"), lat=(C.POS_LAT, "median"), length=(C.LENGTH, "median"),
              width=(C.WIDTH, "median"))  # fmt: skip
    f["v"] = (f["x1"] - f["x0"]) / (f["t1"] - f["t0"]).where(f["t1"] > f["t0"])
    return f


def detect_i24motion_duplicates(df: pd.DataFrame, handovers_lon: np.ndarray) -> pd.DataFrame:
    """Find pairs of fragments that are one vehicle seen twice (a duplicate).

    A pair is a duplicate if the two overlap in time over at least ``DUPLICATE_MIN_OVERLAP`` of the shorter fragment
    and, at the times of the shorter one inside the overlap (the longer interpolated), the median |d difference| is
    at most ``DUPLICATE_MAX_DD_M``, the median |x difference| at most ``DUPLICATE_MAX_DX_LENGTHS`` of the mean length,
    and the length and width differ by at most ``DUPLICATE_MAX_DLENGTH_M`` / ``DUPLICATE_MAX_DWIDTH_M``. Candidates:
    pairs that share a 1-s cell and lie within 10 m along and 2 m across the road there.

    Args:
        df: Corrected positions of one direction (sorted or not).
        handovers_lon: Camera breaks [m] (``attrs["handovers_lon"]`` of the table).

    Returns:
        One row per candidate pair: ``longer``, ``shorter``, the measures, ``duplicate`` (bool), ``place``
        (``handover`` / ``elsewhere``, median position of the shorter fragment within ``HANDOVER_ZONE_M`` of a break)
        and ``state`` (speed of the shorter fragment).
    """
    d = df[[C.ID, C.TIME, C.POS_LON, C.POS_LAT]].sort_values([C.ID, C.TIME])
    t = (d[C.TIME] - df[C.TIME].min()).dt.total_seconds().to_numpy()
    ids = d[C.ID].to_numpy()
    x = d[C.POS_LON].to_numpy(dtype=float)
    y = d[C.POS_LAT].to_numpy(dtype=float)
    sec = np.floor(t).astype(np.int64)
    first = np.r_[True, (ids[1:] != ids[:-1]) | (sec[1:] != sec[:-1])]
    cells = pd.DataFrame({"id": ids[first], "sec": sec[first], "x": x[first], "y": y[first]})
    cells["cx"] = np.floor(cells["x"] / 10.0).astype(np.int64)
    pairs = []
    for shift in (-1, 0, 1):
        other = cells.assign(cx=cells["cx"] + shift)
        m = cells.merge(other, on=["sec", "cx"], suffixes=("_a", "_b"))
        m = m[(m["id_a"] < m["id_b"]) & ((m["x_a"] - m["x_b"]).abs() <= 10.0) & ((m["y_a"] - m["y_b"]).abs() <= 2.0)]
        pairs.append(m[["id_a", "id_b"]])
    cand = pd.concat(pairs).drop_duplicates()
    if cand.empty:
        return pd.DataFrame(columns=["longer", "shorter", "duplicate", "place", "state"])
    frag = _fragment_table(df)
    a, b = frag.loc[cand["id_a"].to_numpy()], frag.loc[cand["id_b"].to_numpy()]
    dur_a, dur_b = (a["t1"] - a["t0"]).to_numpy(), (b["t1"] - b["t0"]).to_numpy()
    overlap = np.minimum(a["t1"].to_numpy(), b["t1"].to_numpy()) - np.maximum(a["t0"].to_numpy(), b["t0"].to_numpy())
    a_short = dur_a < dur_b
    shorter = np.where(a_short, cand["id_a"], cand["id_b"])
    longer = np.where(a_short, cand["id_b"], cand["id_a"])
    share = overlap / np.maximum(np.minimum(dur_a, dur_b), 1e-9)
    out = pd.DataFrame({"longer": longer, "shorter": shorter, "overlap_share": share})
    out = out[out["overlap_share"] >= DUPLICATE_MIN_OVERLAP].reset_index(drop=True)
    cut = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    where = {ids[s]: (s, e) for s, e in zip(cut[:-1], cut[1:])}
    dd, dx = [], []
    for lo_id, sh_id in zip(out["longer"], out["shorter"]):
        s0, e0 = where[lo_id]
        s1, e1 = where[sh_id]
        tl, ts = t[s0:e0], t[s1:e1]
        m = (ts >= tl[0]) & (ts <= tl[-1])
        dx.append(float(np.median(np.abs(np.interp(ts[m], tl, x[s0:e0]) - x[s1:e1][m]))) if m.any() else np.inf)
        dd.append(float(np.median(np.abs(np.interp(ts[m], tl, y[s0:e0]) - y[s1:e1][m]))) if m.any() else np.inf)
    fl, fs = frag.loc[out["longer"].to_numpy()], frag.loc[out["shorter"].to_numpy()]
    out["median_dd_m"] = dd
    out["median_dx_m"] = dx
    out["mean_length_m"] = 0.5 * (fl["length"].to_numpy() + fs["length"].to_numpy())
    out["dlength_m"] = np.abs(fl["length"].to_numpy() - fs["length"].to_numpy())
    out["dwidth_m"] = np.abs(fl["width"].to_numpy() - fs["width"].to_numpy())
    out["duplicate"] = (
        (out["median_dd_m"] <= DUPLICATE_MAX_DD_M)
        & (out["median_dx_m"] <= DUPLICATE_MAX_DX_LENGTHS * out["mean_length_m"])
        & (out["dlength_m"] <= DUPLICATE_MAX_DLENGTH_M)
        & (out["dwidth_m"] <= DUPLICATE_MAX_DWIDTH_M)
    )
    lon = fs["lon"].to_numpy()
    near = np.zeros(len(lon), dtype=bool)
    if len(handovers_lon):
        k = np.clip(np.searchsorted(handovers_lon, lon), 1, len(handovers_lon) - 1)
        near = np.minimum(np.abs(lon - handovers_lon[k - 1]), np.abs(lon - handovers_lon[k])) <= HANDOVER_ZONE_M
        near |= np.abs(lon - handovers_lon[0]) <= HANDOVER_ZONE_M
    out["place"] = np.where(near, "handover", "elsewhere")
    out["state"] = compute_i24motion_traffic_state(fs["v"].to_numpy())
    return out


def detect_i24motion_id_switch_suspects(df: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Count the fragments with a suspected ID switch (counted only, nothing changed).

    * dimension jump: |length| or |width| changes by more than ``SWITCH_DLENGTH_M`` / ``SWITCH_DWIDTH_M`` within
      ``SWITCH_DIM_WINDOW_S`` inside a fragment;
    * lateral sweep: the lateral position moves by more than ``SWITCH_LANES`` lane widths within
      ``SWITCH_SWEEP_WINDOW_S``.

    Args:
        df: Corrected positions of one direction.
        table: Fixed lateral table (lane width along the road).

    Returns:
        One row per fragment with a suspicion: ``id``, ``dim_jump``, ``sweep``, ``max_sweep_lanes`` (largest lateral
        range within the window, in lane widths), ``t_sweep`` (start of that window) and ``state``.
    """
    d = df[[C.ID, C.TIME, C.POS_LON, C.POS_LAT, C.LENGTH, C.WIDTH]].sort_values([C.ID, C.TIME])
    _, _, w = _band(d[C.POS_LON].to_numpy(dtype=float), table)
    d = d.assign(_q=d[C.POS_LAT].to_numpy() / w)
    rows = []
    for fid, f in d.groupby(C.ID, sort=False):
        f = f.set_index(C.TIME)
        if len(f) < 3:
            continue
        win = f"{int(SWITCH_SWEEP_WINDOW_S * 1000)}ms"
        hi = f["_q"].rolling(win).max()
        lo = f["_q"].rolling(win).min()
        sweep = (hi - lo).to_numpy()
        k = int(np.nanargmax(sweep))
        dwin = f"{int(SWITCH_DIM_WINDOW_S * 1000)}ms"
        dl = (f[C.LENGTH].rolling(dwin).max() - f[C.LENGTH].rolling(dwin).min()).max()
        dw = (f[C.WIDTH].rolling(dwin).max() - f[C.WIDTH].rolling(dwin).min()).max()
        dim_jump = bool(dl > SWITCH_DLENGTH_M or dw > SWITCH_DWIDTH_M)
        is_sweep = bool(sweep[k] > SWITCH_LANES)
        if dim_jump or is_sweep:
            span = (f.index[-1] - f.index[0]).total_seconds()
            v = (f[C.POS_LON].iloc[-1] - f[C.POS_LON].iloc[0]) / span if span > 0 else np.nan
            rows.append(
                {
                    "id": fid,
                    "dim_jump": dim_jump,
                    "sweep": is_sweep,
                    "max_sweep_lanes": float(sweep[k]),
                    "t_sweep_end": f.index[k],
                    "duration_s": span,
                    "state": compute_i24motion_traffic_state(v)[0],
                }
            )
    return pd.DataFrame(rows, columns=["id", "dim_jump", "sweep", "max_sweep_lanes", "t_sweep_end", "duration_s",
                                       "state"])  # fmt: skip


def detect_i24motion_other_carriageway(raw: pd.DataFrame) -> pd.Series:
    """Mark the fragments that lie on the other carriageway.

    A fragment is on the other carriageway if the median of its lateral position lies beyond the median line of the
    road (``y`` of the provider with the sign of the other direction). Whole fragments are marked, never single
    positions, so a vehicle of this direction that drifts towards the median keeps all its positions. On
    2022-11-22 the distribution of these medians has almost no mass between 0 and 6 ft: the marked fragments are
    detections of the other direction or mis-mapped, not vehicles in the HOV lane.

    Args:
        raw: Output of ``read_i24motion`` (columns ``id``, ``y_ft``; ``attrs["direction"]``).

    Returns:
        Boolean Series aligned with ``raw``: True for the positions of fragments on the other carriageway.
    """
    toward_own_side_ft: pd.Series = -raw.attrs["direction"] * raw["y_ft"]
    return toward_own_side_ft.groupby(raw[C.ID]).transform("median") < 0.0


def detect_i24motion_off_mainline(
    raw: pd.DataFrame,
    *,
    bin_m: float = CENTRE_BIN_M,
    margin_lanes: float = OFF_MAINLINE_MARGIN_LANES,
    ramp_margin_m: float = RAMP_MASK_MARGIN_M,
) -> pd.Series:
    """Mark the positions off the main carriageway: ramps, auxiliary lanes, outside its band, implausible fragments.

    The band of the main carriageway follows the lane centres (``estimate_i24motion_lane_centres`` on ``raw``,
    smoothed over five sections): lane 1 centre minus ``0.5 + margin_lanes`` lane widths to lane 4 centre plus the
    same. Inside a ramp mask (an auxiliary-lane zone of the corridor site file widened by ``ramp_margin_m``), the
    band ends half a lane width outside the lane-1 centre: the positions beyond lie on the auxiliary lane or the
    ramp. Use the corrected positions (``compute_i24motion_corrected_lateral``).

    Fragments whose lateral range exceeds half a lane width and ``LATERAL_PER_LONGITUDINAL_MAX`` of their
    longitudinal travel are marked as a whole: on 2022-11-22 these are near-stationary detections that slide across
    several lanes (11 m within 6 m of travel), which no vehicle does; a lane change moves 3.7 m over 50 m or more.

    Args:
        raw: Output of ``read_i24motion`` of one direction, after the lateral correction.
        bin_m: Length of the sections of the lane centres [m].
        margin_lanes: Margin of the band outside the outer half lanes, in lane widths.
        ramp_margin_m: Widening of the ramp masks at both ends [m].

    Returns:
        Boolean Series aligned with ``raw``: True for positions off the main carriageway.
    """
    centres = estimate_i24motion_lane_centres(raw, bin_m=bin_m).set_index("lon")
    smooth = centres[["c1", "c4"]].rolling(5, center=True, min_periods=1).median().interpolate(limit_direction="both")
    width = (smooth["c4"] - smooth["c1"]) / (_MAIN_LANES - 1)
    lon = raw[C.POS_LON].to_numpy(dtype=float)
    c1 = np.interp(lon, smooth.index, smooth["c1"])
    c4 = np.interp(lon, smooth.index, smooth["c4"])
    w = np.interp(lon, smooth.index, width)
    in_mask = _in_ramp_mask(lon, read_i24motion_zones(raw.attrs["direction"], x_origin_ft=raw.attrs["x_origin_ft"]),
                            ramp_margin_m)  # fmt: skip
    right_edge = np.where(in_mask, c1 - 0.5 * w, c1 - (0.5 + margin_lanes) * w)
    lat = raw[C.POS_LAT].to_numpy(dtype=float)
    off = (lat < right_edge) | (lat > c4 + (0.5 + margin_lanes) * w)
    by_fragment = raw.groupby(C.ID)
    lateral = by_fragment[C.POS_LAT].transform(lambda d: d.quantile(0.95) - d.quantile(0.05)).to_numpy()
    travel = by_fragment[C.POS_LON].transform(lambda d: d.max() - d.min()).to_numpy()
    implausible = (lateral > 0.5 * w) & (lateral > LATERAL_PER_LONGITUDINAL_MAX * travel)
    return pd.Series(off | implausible, index=raw.index)


def compute_i24motion_edge_labels(
    tracks: pd.DataFrame,
    *,
    edge_s: float = EDGE_SETTLING_S,
    min_duration_s: float = EDGE_SETTLING_MIN_DURATION_S,
    lane_columns: tuple[str, ...] = (C.LANE_FIXED, C.LANE),
) -> pd.DataFrame:
    """Give the first and last ``edge_s`` of every fragment the lane of its nearest interior sample.

    The provider's lateral positions settle at the ends of a fragment (camera entry and exit), so a label change
    there is mostly an artefact. In fragments of at least ``min_duration_s``, every sample within ``edge_s`` of the
    start takes the label of the first sample after it, every sample within ``edge_s`` of the end the label of the
    last sample before it; the samples are kept and flagged ``edge_settling``. Shorter fragments are unchanged.

    Args:
        tracks: Pipeline output (``TrackFrame``) of one direction; rows with lane -1 keep it.
        edge_s: Length of the settling at each end [s].
        min_duration_s: Shortest fragment that is changed [s].
        lane_columns: Lane columns to change (those present).

    Returns:
        A copy of ``tracks`` with the labels changed and the boolean column ``edge_settling``.
    """
    out = tracks.copy()
    t = out.groupby(C.ID)[C.TIME]
    since_start = (out[C.TIME] - t.transform("min")).dt.total_seconds()
    to_end = (t.transform("max") - out[C.TIME]).dt.total_seconds()
    long_enough = (since_start + to_end) >= min_duration_s
    head, tail = long_enough & (since_start < edge_s), long_enough & (to_end < edge_s)
    out["edge_settling"] = head | tail
    order = out.sort_values([C.ID, C.TIME]).index
    for column in (c for c in lane_columns if c in out):
        interior = out[column].where(~out["edge_settling"])
        ordered = interior.loc[order].groupby(out.loc[order, C.ID])
        filled = ordered.bfill().where(head.loc[order]).fillna(ordered.ffill().where(tail.loc[order]))
        out.loc[order, column] = filled.fillna(out.loc[order, column]).astype(out[column].dtype)
    return out


def detect_i24motion_off_coverage(
    raw: pd.DataFrame, *, section_m: float = 100.0, min_share: float = COVERAGE_MIN_SHARE
) -> pd.DataFrame:
    """Find the sections at the ends of the covered road where the cameras' coverage thins out.

    From each end of the observed road inwards, sections of ``section_m`` count as off coverage while their number
    of positions is below ``min_share`` of the median section; the first section above it ends the search. Sections
    inside the corridor are never off coverage, however few positions they have.

    Args:
        raw: Positions of one direction (``pos_lon`` [m]), e.g. the window of ``read_i24motion``.
        section_m: Length of a section [m].
        min_share: Share of the median number of positions per section below which an end section is off coverage.

    Returns:
        One row per section: ``lon_start`` [m], ``n`` (positions) and ``off_coverage`` (bool).
    """
    section = np.floor(raw[C.POS_LON].to_numpy(dtype=float) / section_m).astype(np.int64)
    count = pd.Series(section).value_counts().sort_index()
    count = count.reindex(range(int(count.index.min()), int(count.index.max()) + 1), fill_value=0)
    low = (count < min_share * count.median()).to_numpy()  # type: ignore[operator]  # stubs: no Series[int] < float
    off = np.zeros(len(count), dtype=bool)
    for order in (range(len(count)), range(len(count) - 1, -1, -1)):
        for k in order:
            if not low[k]:
                break
            off[k] = True
    return pd.DataFrame({"lon_start": count.index.to_numpy() * section_m, "n": count.to_numpy(), "off_coverage": off})


def _in_ramp_mask(lon: np.ndarray, zones: pd.DataFrame, margin_m: float) -> np.ndarray:
    """Return whether each position lies in an auxiliary-lane zone widened by ``margin_m``."""
    mask = np.zeros(len(lon), dtype=bool)
    for start, end in zip(zones["lon_start"], zones["lon_end"]):
        mask |= (lon >= start - margin_m) & (lon <= end + margin_m)
    return mask
