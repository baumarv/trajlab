# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION lateral correction (M4): the error of each camera's mapping to the road, per camera and lane.

Main functions: ``estimate_i24motion_lateral_offsets`` (the correction surface per camera section and lane, with the
camera breaks), ``compute_i24motion_corrected_lateral`` (subtract it), ``read_i24motion_reference_table`` (the shipped
tables of INCEPTION v1.0, 2022-11-22, per traffic state) and ``estimate_i24motion_window_state`` (which of them fits
a window).

Why (lateral profiles of INCEPTION v1.0, 2022-11-22, 10-min windows; ``docs/datasets/i24_motion.md``): the lane
centres form a saw-tooth along the road. Within the section of one camera they drift by a few decimetres and step
back where the next camera takes over (up to 3 m at one hand-over). All lanes move together, so it is an error of the
camera's mapping to the road, not of the road's reference line. The alignment of the pipeline
(``docs/pipeline/03_alignment.md``) smooths along the road and keeps most of it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from trajlab import conventions as C
from trajlab.io.readers.i24_motion_day import compute_i24motion_mm

__all__ = [
    "CENTRE_BIN_M",
    "CONGESTED_BELOW_KMH",
    "HANDOVER_MIN_DISTANCE_M",
    "JUMP_BREAK_M",
    "LATERAL_MODELS",
    "OFFSET_BIN_M",
    "REFERENCE_TABLES",
    "REFERENCE_WINDOW_M",
    "LateralModel",
    "WindowState",
    "compute_i24motion_corrected_lateral",
    "estimate_i24motion_lane_centres",
    "estimate_i24motion_lateral_offsets",
    "estimate_i24motion_window_state",
    "read_i24motion_reference_table",
    "read_i24motion_table",
    "write_i24motion_table",
]

#: Length of the sections in which the lane centres are estimated [m]: short against a camera section (about
#: 100-200 m between hand-overs) and long enough for several hundred positions per section in a 10-min window.
CENTRE_BIN_M = 20.0
#: Length of the running median that is the smooth reference of the lane centres [m]: several camera sections, so
#: that it follows the road (lanes that widen or drift over hundreds of meters) and not one camera.
REFERENCE_WINDOW_M = 500.0
#: Smallest distance between two camera hand-overs [m]; the poles are about 160 m apart (pole layer).
HANDOVER_MIN_DISTANCE_M = 80.0
#: Length of the sections of the lateral correction [m] (10 m cells of the surface model).
OFFSET_BIN_M = 10.0
#: Models of the lateral error per camera section (``estimate_i24motion_lateral_offsets``), simplest first.
LATERAL_MODELS = ("linear", "quadratic", "affine", "surface")
LateralModel = Literal["linear", "quadratic", "affine", "surface"]
#: Lane width [m] used to recognise lane changes in the estimate: 12 ft, the upper end of the documented 11.5-12 ft.
_LANE_WIDTH_M = 12.0 * 0.3048
#: A break of the correction also where all four lane centres step together by more than this [m] within
#: ``_STEP_SPAN_M``: such a step is a change of the camera mapping, not of the road, whose lanes run smoothly.
JUMP_BREAK_M = 0.5
_STEP_SPAN_M = 20.0
#: Lane peaks: histogram bin [m], smoothing [bins], relative prominence, smallest distance [m] and the range of
#: neighbouring distances [lane widths] for four main lanes (as in ``trajlab.analysis.quality.lane_count``).
_PEAK_BIN_M, _PEAK_SMOOTH, _PEAK_PROMINENCE, _PEAK_DISTANCE_M, _EVEN = 0.15, 5, 0.03, 2.1, (0.8, 1.25)
#: Fewest positions of a section for its lane centres.
_MIN_POINTS = 300
#: Number of main lanes of the corridor (site files ``i24_eb`` / ``i24_wb``).
_MAIN_LANES = 4
#: A window is congested if the duration-weighted median of its fragment mean speeds is below this [km/h]: on
#: 2022-11-22 WB 07:30-07:40 had 38 km/h with 47 % of the samples below 36 km/h, WB 09:10 and EB 07:30 were free.
CONGESTED_BELOW_KMH = 40.0
#: Traffic state of a window for the choice of the reference table.
WindowState = Literal["congested", "free"]
#: The shipped lateral tables (``data/``; ``read_i24motion_reference_table``): (direction, state) -> development
#: window of 2022-11-22 (INCEPTION v1.0) on which the surface model was estimated.
REFERENCE_TABLES = {
    (-1, "congested"): "WB 07:30-07:40 (congested)",
    (-1, "free"): "WB 09:10-09:20 (free flow)",
    (1, "free"): "EB 07:30-07:40 (free flow; also used for congested EB windows)",
}
_DATA = Path(__file__).resolve().parent / "data"


def estimate_i24motion_lane_centres(raw: pd.DataFrame, *, bin_m: float = CENTRE_BIN_M) -> pd.DataFrame:
    """Estimate the four main-lane centres per section of the road from the lateral positions.

    Per section, the lane peaks are the maxima of the histogram of ``pos_lat``; a candidate is a set of four
    neighbouring peaks with even distances (0.8-1.25 of their mean). Sections with exactly one candidate fix the
    lanes; where an auxiliary lane, a ramp beside the road or a second camera view gives several candidates, the one
    closest to the running median of the unambiguous sections is taken. Each centre is the median of the positions
    within 0.6 m of its peak.

    Args:
        raw: Positions of one direction (``pos_lon``, ``pos_lat`` [m]), e.g. ``read_i24motion`` output.
        bin_m: Length of a section [m].

    Returns:
        One row per section with enough positions: ``lon`` (centre of the section) [m], ``c1`` ... ``c4`` (lane 1 =
        rightmost, lowest ``pos_lat``) [m], NaN where the four lanes are not found, and ``n`` (positions).
    """
    section = np.floor(raw[C.POS_LON].to_numpy(dtype=float) / bin_m).astype(np.int64)
    lat = raw[C.POS_LAT].to_numpy(dtype=float)
    order = np.argsort(section, kind="stable")
    keys, starts = np.unique(section[order], return_index=True)
    parts = [lat[part] for part in np.split(order, starts[1:])]
    candidates = [_candidates(p) for p in parts]
    # 1. sections with exactly one set of four evenly spaced lane peaks fix the lanes; 2. every other section takes
    # the set closest to the running median of those (an auxiliary lane next to lane 1 is evenly spaced as well)
    unique = np.array([c[0] if len(c) == 1 else [np.nan] * _MAIN_LANES for c in candidates], dtype=float)
    running_median = pd.DataFrame(unique).rolling(7, center=True, min_periods=1).median()
    reference = running_median.interpolate(limit_direction="both").to_numpy()
    rows = []
    for key, part, options, ref in zip(keys, parts, candidates, reference):
        if not options:
            chosen = [np.nan] * _MAIN_LANES
        elif np.isfinite(ref).all():
            chosen = min(options, key=lambda c: float(np.abs(np.asarray(c) - ref).sum()))
        else:
            chosen = options[0]
        rows.append([(key + 0.5) * bin_m, *chosen, len(part)])
    return pd.DataFrame(rows, columns=["lon", "c1", "c2", "c3", "c4", "n"])


def estimate_i24motion_lateral_offsets(
    raw: pd.DataFrame,
    *,
    model: LateralModel = "surface",
    bin_m: float = OFFSET_BIN_M,
    reference_m: float = REFERENCE_WINDOW_M,
) -> pd.DataFrame:
    """Estimate the lateral error of every camera section, with breaks only at the camera hand-overs.

    1. Positions used: only fragments without a lane change (lateral range below half a lane width), so that real
       lane changes are not taken for error. Merging and diverging ramp vehicles change lanes and drop out with
       them; vehicles that stay on an auxiliary lane form a peak of their own, which the choice of the four main
       lanes leaves aside. The main lanes inside the ramp masks are therefore corrected like the rest of the road.
    2. Lane centres per ``bin_m`` (``estimate_i24motion_lane_centres``); the smooth centre of each lane is its
       running median over ``reference_m``; the error ``e_k(s)`` is the difference.
    3. Camera hand-overs are the peaks of the density of fragment starts and ends along the road (at least twice
       the median count per section, ``HANDOVER_MIN_DISTANCE_M`` apart): the provider's fragments end where a camera
       hands over. Further breaks are where all four lane centres step together by more than
       ``JUMP_BREAK_M`` within 20 m (a step of the mapping without a cluster of fragment ends, e.g. eastbound MM
       61.25 on 2022-11-22); such a break replaces a hand-over from the fragment ends within 20 m, because it is
       located by the lane centres themselves.
    4. Per camera section, the error is modelled (least squares with Huber weights, all lanes together):

       * ``"linear"``: ``a + b s``;
       * ``"quadratic"``: ``a + b s + q s^2``;
       * ``"affine"``: ``a + b s + c d + e s d`` (``d``: smooth lane centre; the error may differ across the
         lanes, i.e. the lane width per camera);
       * ``"surface"``: ``e_k(s)`` itself per lane, smoothed along ``s`` by a running median of three sections;
         sections without the four lanes take the linear model of their camera.

    The correction keeps the order of the lanes: it moves their common position and, for ``"affine"`` and
    ``"surface"``, their width per camera.

    Args:
        raw: Output of ``read_i24motion`` of one direction, without the fragments of the other carriageway, over the
            time used for the estimate (e.g. ``in_window``).
        model: Model of the error per camera section (above).
        bin_m: Length of the sections of the lane centres [m].
        reference_m: Length of the running median of the smooth lane centres [m].

    Returns:
        One row per section and lane: ``lon`` (centre of the section) [m], ``mm`` [mi], ``camera`` (number of the
        camera section along ``pos_lon``), ``lane`` (1-4, 1 = rightmost), ``centre_m`` (smooth lane centre, ``d``),
        ``measured_m`` (``e_k``, NaN where excluded or not found) and ``offset_m`` (the model, subtracted from
        ``pos_lat``); ``attrs``: ``model``, ``handovers_lon`` [m] (all breaks, sorted) and ``jump_breaks_lon`` [m] (the
        breaks from common steps of the lane centres).

    Raises:
        ValueError: If ``model`` is not one of ``LATERAL_MODELS``.
    """
    if model not in LATERAL_MODELS:
        raise ValueError(f"model must be one of {LATERAL_MODELS}, got {model!r}")
    direction = raw.attrs["direction"]
    lon_all = raw[C.POS_LON].to_numpy(dtype=float)
    by_fragment = raw.groupby(C.ID)[C.POS_LAT]
    spread = by_fragment.transform(lambda d: d.quantile(0.95)) - by_fragment.transform(lambda d: d.quantile(0.05))
    usable = (spread < 0.5 * _LANE_WIDTH_M).to_numpy()
    grid = (np.arange(np.floor(lon_all.min() / bin_m), np.floor(lon_all.max() / bin_m) + 1) + 0.5) * bin_m
    lanes = estimate_i24motion_lane_centres(raw[usable], bin_m=bin_m).set_index("lon")[["c1", "c2", "c3", "c4"]]
    lanes = lanes.reindex(grid)
    window = max(3, int(round(reference_m / bin_m)))
    smooth = lanes.rolling(window, center=True, min_periods=3).median().interpolate(limit_direction="both")
    error = (lanes - smooth).to_numpy()
    jumps = _common_steps(grid, lanes.to_numpy(), bin_m)
    from_ends = _handovers(raw, bin_m)
    # a common step is located by the lane centres themselves: it replaces a hand-over from the fragment ends nearby
    near_jump = [jumps.size > 0 and np.abs(jumps - h).min() <= _STEP_SPAN_M for h in from_ends]
    handovers = np.sort(np.r_[from_ends[~np.asarray(near_jump, dtype=bool)], jumps])
    camera = np.searchsorted(handovers, grid)
    offset = np.zeros(error.shape)
    for k in np.unique(camera):
        rows = camera == k
        offset[rows] = _camera_model(grid[rows], smooth.to_numpy()[rows], error[rows], model)
    table = pd.DataFrame(
        {
            "lon": np.repeat(grid, _MAIN_LANES),
            "mm": np.repeat(compute_i24motion_mm(grid, direction), _MAIN_LANES),
            "camera": np.repeat(camera, _MAIN_LANES),
            "lane": np.tile(np.arange(1, _MAIN_LANES + 1), len(grid)),
            "centre_m": smooth.to_numpy().ravel(),
            "measured_m": error.ravel(),
            "offset_m": offset.ravel(),
        }
    )
    table.attrs.update({"model": model, "handovers_lon": handovers.tolist(), "jump_breaks_lon": jumps.tolist()})
    return table


def compute_i24motion_corrected_lateral(raw: pd.DataFrame, offsets: pd.DataFrame) -> pd.DataFrame:
    """Subtract the lateral error from ``pos_lat``.

    Within a camera section the error of each lane is interpolated linearly along the road between the section
    centres and held beyond the outer ones, so the correction steps only at the hand-overs, where the error steps as
    well; across the road it is interpolated linearly between the smooth lane centres and held outside lanes 1
    and 4. Within 20 m of a break, a position takes the camera on the side of the break where the median position of
    its fragment lies.

    Args:
        raw: Output of ``read_i24motion`` of one direction (not modified).
        offsets: Result of ``estimate_i24motion_lateral_offsets`` for the same direction and origin.

    Returns:
        A copy of ``raw`` with ``pos_lat`` and the geometry corrected, the uncorrected value in ``pos_lat_provider``
        and ``attrs["lateral_model"]``.
    """
    out = raw.copy()
    lon = out[C.POS_LON].to_numpy(dtype=float)
    lat = out[C.POS_LAT].to_numpy(dtype=float)
    breaks = np.asarray(offsets.attrs.get("handovers_lon", []), dtype=float)
    camera = np.searchsorted(breaks, lon)
    if breaks.size:
        # close to a break, a position belongs to the camera of its fragment: the provider's fragments are the
        # detections of one camera, and a vehicle position (its centre) near the break can lie on either side of it
        right = np.clip(camera, 0, breaks.size - 1)
        left = np.clip(camera - 1, 0, breaks.size - 1)
        nearest = np.where(np.abs(lon - breaks[left]) <= np.abs(lon - breaks[right]), left, right)
        near = np.abs(lon - breaks[nearest]) < _STEP_SPAN_M
        fragment_lon = out.groupby(C.ID)[C.POS_LON].transform("median").to_numpy()
        side = np.where(fragment_lon >= breaks[nearest], nearest + 1, nearest)
        camera = np.where(near, side, camera)
    shift = np.zeros(len(lon))
    for k, part in offsets.groupby("camera"):
        sel = np.flatnonzero(camera == k)
        offset = part.pivot(index="lon", columns="lane", values="offset_m")
        centre = part.pivot(index="lon", columns="lane", values="centre_m")
        s = offset.index.to_numpy()
        lane_offset = np.column_stack([np.interp(lon[sel], s, offset[j].to_numpy()) for j in offset.columns])
        lane_centre = np.column_stack([np.interp(lon[sel], s, centre[j].to_numpy()) for j in centre.columns])
        shift[sel] = _across_lanes(lat[sel], lane_centre, lane_offset)
    out["pos_lat_provider"] = out[C.POS_LAT]
    out[C.POS_LAT] = lat - shift
    if C.GEOMETRY in out:
        import geopandas as gpd

        out = gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out[C.POS_LON], out[C.POS_LAT]))
    out.attrs = {**raw.attrs, "lateral_model": offsets.attrs.get("model")}
    return out


def write_i24motion_table(table: pd.DataFrame, path: Path | str) -> None:
    """Write a lateral table as CSV, with its ``attrs`` (model, camera breaks) in ``<path>.json``.

    The floats are written with 17 significant digits, so that ``read_i24motion_table`` returns them to the last bit.

    Args:
        table: Result of ``estimate_i24motion_lateral_offsets``.
        path: CSV file to write; the ``attrs`` go to the same name with ``.json`` appended.
    """
    path = Path(path)
    table.to_csv(path, index=False, float_format="%.17g")
    Path(f"{path}.json").write_text(json.dumps(table.attrs, indent=1))


def read_i24motion_table(path: Path | str) -> pd.DataFrame:
    """Read a lateral table written by ``write_i24motion_table`` (exact to the last bit).

    Args:
        path: CSV file of the table; its ``attrs`` are read from the same name with ``.json`` appended.

    Returns:
        The table of ``estimate_i24motion_lateral_offsets`` with its ``attrs``.
    """
    table = pd.read_csv(path, float_precision="round_trip")
    table.attrs = json.loads(Path(f"{path}").with_name(Path(path).name + ".json").read_text())
    return table


def read_i24motion_reference_table(direction: int, state: WindowState) -> pd.DataFrame:
    """Read the shipped lateral table of one direction and traffic state (INCEPTION v1.0, November 2022).

    The tables are ``estimate_i24motion_lateral_offsets`` (surface model) of the 2022-11-22 development windows
    (``REFERENCE_TABLES``). Applied to 2022-11-23 they kept the lane-centre deviation at p95 0.16-0.27 m and moved
    the cells by a median of 0.03-0.05 m (``docs/datasets/i24_motion.md``). They hold for the camera layout of
    INCEPTION v1.0 in November 2022; for other days of that release, estimate a table on the window and compare.
    Eastbound has one table for both states (its development window was free flow).

    Args:
        direction: +1 (EB) or -1 (WB).
        state: Traffic state of the window (``estimate_i24motion_window_state``).

    Returns:
        The table, as ``read_i24motion_table`` returns it.

    Raises:
        ValueError: If ``direction`` is not +1 or -1, or ``state`` is not ``"congested"`` or ``"free"``.
    """
    if direction not in (1, -1):
        raise ValueError(f"direction must be +1 (EB) or -1 (WB), got {direction!r}")
    if state not in ("congested", "free"):
        raise ValueError(f"state must be 'congested' or 'free', got {state!r}")
    name = "eb" if direction > 0 else ("wb_cong" if state == "congested" else "wb")
    return read_i24motion_table(_DATA / f"lateral_2211_{name}.csv")


def estimate_i24motion_window_state(raw: pd.DataFrame) -> tuple[WindowState, float]:
    """Estimate the traffic state of a window, which selects the reference table.

    The state is the duration-weighted median of the mean speeds of the fragments with positions in the window
    (``|pos_lon end - pos_lon start| / duration``, fragments of at least 1 s): below ``CONGESTED_BELOW_KMH``
    congested, else free.

    Args:
        raw: Window of one direction with ``in_window`` (``read_i24motion_window`` output).

    Returns:
        The state and the median speed [km/h].
    """
    f = (
        raw[raw["in_window"]]
        .groupby(C.ID)
        .agg(x0=(C.POS_LON, "first"), x1=(C.POS_LON, "last"), t0=(C.TIME, "first"), t1=(C.TIME, "last"))
    )
    dur = (f["t1"] - f["t0"]).dt.total_seconds().to_numpy()
    ok = dur >= 1.0
    v = np.abs((f["x1"] - f["x0"]).to_numpy())[ok] / dur[ok] * 3.6
    o = np.argsort(v)
    c = np.cumsum(dur[ok][o])
    median = float(v[o][np.searchsorted(c, 0.5 * c[-1])])
    return ("congested" if median < CONGESTED_BELOW_KMH else "free"), median


def _common_steps(grid: np.ndarray, lanes: np.ndarray, bin_m: float) -> np.ndarray:
    """Return ``pos_lon`` [m] where all four lane centres step together by more than ``JUMP_BREAK_M`` within 20 m.

    A run of neighbouring sections that all qualify gives one break, at the largest common step, placed between the
    two neighbouring sections with the largest step within it.
    """
    lag = max(1, int(round(_STEP_SPAN_M / bin_m)))
    step = lanes[lag:] - lanes[:-lag]
    same_sign = (np.sign(step) == np.sign(step[:, :1])).all(axis=1)
    common = np.where(same_sign, np.abs(step).min(axis=1), 0.0)
    common = np.nan_to_num(common)
    hit = common > JUMP_BREAK_M
    breaks = []
    k = 0
    while k < len(hit):
        if hit[k]:
            run_end = k
            while run_end + 1 < len(hit) and hit[run_end + 1]:
                run_end += 1
            best = k + int(np.argmax(common[k : run_end + 1]))
            single = np.nan_to_num(np.abs(np.diff(lanes[best : best + lag + 1], axis=0)).mean(axis=1))
            breaks.append(grid[best + int(np.argmax(single))] + bin_m / 2.0)  # between the two sections
            k = run_end + 1
        else:
            k += 1
    return np.asarray(breaks, dtype=float)


def _candidates(lat: np.ndarray) -> list[list[float]]:
    """Return every set of four neighbouring, evenly spaced lane peaks of one section as lane centres [m].

    The sets are sorted by their summed peak height (highest first); each centre is the median of the positions
    within 0.6 m of its peak. Empty for too few positions.
    """
    lat = lat[np.isfinite(lat)]
    if len(lat) < _MIN_POINTS:
        return []
    edges = np.arange(lat.min() - 1.0, lat.max() + 1.0, _PEAK_BIN_M)
    counts, _ = np.histogram(lat, edges)
    smooth = np.convolve(counts, np.ones(_PEAK_SMOOTH) / _PEAK_SMOOTH, "same")
    peaks, _ = find_peaks(
        smooth, prominence=_PEAK_PROMINENCE * smooth.max(), distance=int(_PEAK_DISTANCE_M / _PEAK_BIN_M)
    )
    sets = []
    for k in range(len(peaks) - _MAIN_LANES + 1):
        candidate = peaks[k : k + _MAIN_LANES]
        spacing = np.diff(edges[candidate])
        if ((spacing >= _EVEN[0] * spacing.mean()) & (spacing <= _EVEN[1] * spacing.mean())).all():
            centres = [float(np.median(lat[np.abs(lat - p) < 0.6])) for p in edges[candidate] + _PEAK_BIN_M / 2]
            sets.append((float(smooth[candidate].sum()), centres))
    return [c for _, c in sorted(sets, key=lambda item: -item[0])]


def _handovers(raw: pd.DataFrame, bin_m: float) -> np.ndarray:
    """Return ``pos_lon`` [m] of the camera hand-overs: peaks of the density of fragment starts and ends."""
    ends = raw.groupby(C.ID)[C.POS_LON].agg(["min", "max"])
    count = (pd.concat([ends["min"], ends["max"]]) // bin_m).astype(int).value_counts().sort_index()
    count = count.reindex(range(count.index.min(), count.index.max() + 1), fill_value=0)
    peaks, _ = find_peaks(
        count.to_numpy(), height=2 * count.median(), distance=max(1, int(HANDOVER_MIN_DISTANCE_M / bin_m))
    )
    bounds: np.ndarray = (count.index.to_numpy()[peaks] + 0.5) * bin_m
    return bounds


def _camera_model(s: np.ndarray, centre: np.ndarray, error: np.ndarray, model: str) -> np.ndarray:
    """Return the modelled error of one camera section per section centre and lane (shape of ``error``)."""
    ss = np.broadcast_to(((s - s.mean()) / 100.0)[:, None], error.shape)  # hundreds of meters: well conditioned
    dd = centre - np.nanmean(centre)
    ones = np.ones(error.shape)
    columns = {"linear": [ones, ss], "quadratic": [ones, ss, ss**2], "affine": [ones, ss, dd, ss * dd]}
    design = np.stack([c.ravel() for c in columns["linear" if model == "surface" else model]], axis=1)
    y = error.ravel()
    ok = np.isfinite(y) & np.isfinite(design).all(axis=1)
    if ok.sum() < design.shape[1] + 1:
        fitted = np.full(error.shape, float(np.nanmedian(y)) if np.isfinite(y).any() else 0.0)
    else:
        fitted = (design @ _huber_fit(design[ok], y[ok])).reshape(error.shape)
    if model != "surface":
        return fitted
    surface = pd.DataFrame(error).rolling(3, center=True, min_periods=1).median().to_numpy()
    return np.where(np.isfinite(surface), surface, fitted)


def _huber_fit(design: np.ndarray, y: np.ndarray, k: float = 1.345, iterations: int = 10) -> np.ndarray:
    """Return least-squares coefficients with Huber weights (iteratively reweighted; Huber 1964, k = 1.345 sigma)."""
    weights = np.ones(len(y))
    beta = np.zeros(design.shape[1])
    for _ in range(iterations):
        root = np.sqrt(weights)
        beta = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
        residual = y - design @ beta
        scale = 1.4826 * float(np.median(np.abs(residual - np.median(residual)))) or 1.0
        weights = np.minimum(1.0, k * scale / np.maximum(np.abs(residual), 1e-12))
    return np.asarray(beta)


def _across_lanes(lat: np.ndarray, centre: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Interpolate the lane offsets linearly in ``pos_lat`` between the lane centres (held outside), per row."""
    order = np.argsort(centre, axis=1)
    centre = np.take_along_axis(centre, order, axis=1)
    offset = np.take_along_axis(offset, order, axis=1)
    out = np.where(lat <= centre[:, 0], offset[:, 0], offset[:, -1])
    for j in range(centre.shape[1] - 1):
        lo, hi = centre[:, j], centre[:, j + 1]
        inside = (lat > lo) & (lat <= hi)
        gap = np.where(hi > lo, hi - lo, 1.0)
        out = np.where(inside, offset[:, j] + (lat - lo) / gap * (offset[:, j + 1] - offset[:, j]), out)
    return out
