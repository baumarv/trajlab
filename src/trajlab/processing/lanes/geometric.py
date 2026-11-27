# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Derive the lane geometry of a site: lane tracks, ramp classification, lane assignment and label checks.

The functions work in the Frenet frame of a ``processing.reference_line.road_reference.RoadReference`` that runs
**parallel to the lanes**, so that a physical lane has a nearly constant lateral offset ``d`` along ``s``. The lane
layout comes from a map (``direction_reference`` + ``RoadReference.lane_layout`` on OpenDRIVE boundaries) or, for
sites without a map, from the vehicles (``layout_from_trajectories``: peaks of the lateral-position density per
section).

* ``lane_tracks``: links the lane intervals of consecutive sections into tracks (one per physical lane), with start,
  end, width at the ends, the drift of ``d`` and the map types along the track.
* ``classify_site``: main lanes (tracks continuous over the observed section, counted from the left) and the
  auxiliary lane next to the rightmost main lane, classified as ``acceleration_lane_drop`` (enters from a ramp or
  starts inside the section and ends with a taper in view), ``lane_add`` (continues to the end of view and the main
  lane count grows), ``weaving`` (leaves as an exit lane), ``diverge`` (exit lanes only) or ``unclear``; with the
  evidence used.
* ``assign_lanes_geometric``: lane per point in the pipeline convention (1 = rightmost main lane, increasing to the
  left; 0 = auxiliary lane next to lane 1; -1 elsewhere), with a hysteresis band at the lane boundaries.
* ``check_labels``: provider labels that cover two physical lanes (bimodal ``d`` within one label and section) or two
  labels that describe one physical lane.

Runs shorter than 1 s are merged later by the pipeline's lane cleaning (``trajectory_frame``), as for every source.

Lane convention: 1 = rightmost main lane, increasing to the left; 0 = auxiliary lane; -1 = not assigned. ``s`` [m]
runs along the travel direction, ``d`` [m] is positive to the left.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab.processing.reference_line.road_reference import RoadReference
from trajlab.typing import FloatArray

#: Lane width [m] assumed when only one lane centre is known (no neighbour to measure it from).
SINGLE_LANE_WIDTH_M = 3.6
DRIVABLE = ("driving", "onRamp", "offRamp", "entry", "exit", "mwyEntry", "mwyExit")


def direction_reference(
    boundaries: pd.DataFrame,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    ids: npt.ArrayLike,
    bin_m: float = 5.0,
    ds: float = 0.5,
) -> tuple[RoadReference, pd.DataFrame]:
    """Build the reference line of one travel direction parallel to its lanes from an OpenDRIVE map.

    1. A provisional reference from the vehicles (``RoadReference.from_trajectories``), oriented along travel.
    2. The map's drivable lanes are projected; lanes outside the lateral range of the vehicles (opposite carriageway)
       are dropped.
    3. In bins along ``s`` the leftmost drivable ``driving`` lane is taken; its centre points (continuous across
       roads) give the final reference by a smoothing spline. Main lanes are then parallel to it.

    Args:
        boundaries: OpenDRIVE lane boundaries (rows as read for ``RoadReference.lane_layout``, with ``type``,
            ``x_centre``, ``y_centre``).
        x: Vehicle x positions of the direction [m], map coordinates.
        y: Vehicle y positions [m], same length.
        ids: Vehicle ID per point, used to orient the line along travel.
        bin_m: Bin length along ``s`` [m] for picking the leftmost lane.
        ds: Sample spacing of the reference line [m].

    Returns:
        ``(reference, layout)``: the reference line and the lane layout (``RoadReference.lane_layout`` columns)
        projected into its frame and restricted to the lateral range of the direction's vehicles.
    """
    sub_x, sub_y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ref0 = _oriented(RoadReference.from_trajectories(sub_x, sub_y, ds=ds), sub_x, sub_y, ids)
    b = boundaries[boundaries["type"].isin(DRIVABLE)].reset_index(drop=True)
    lay0 = ref0.lane_layout(b)
    _, d_veh = ref0.project(sub_x, sub_y)
    lo, hi = np.quantile(d_veh, [0.002, 0.998])
    lay0 = lay0[(lay0["d_centre"] > lo - 2.0) & (lay0["d_centre"] < hi + 2.0)]
    drv = lay0[(lay0["type"] == "driving") & (lay0["width"] > 2.5)].copy()
    drv["k"] = (drv["s_ref"] // bin_m).astype(int)
    left = drv.loc[drv.groupby("k")["d_centre"].idxmax()]
    # keep the points of the leftmost lane band (robust against a single map lane crossing the median)
    med = left["d_centre"].rolling(9, center=True, min_periods=1).median()
    left = left[(left["d_centre"] - med).abs() < 1.5].sort_values("s_ref")
    xy = b.loc[left.index, ["x_centre", "y_centre"]].to_numpy()  # the layout keeps the boundary rows' index
    ref = _oriented(RoadReference.from_polyline(xy, smooth_m=0.05, ds=ds), sub_x, sub_y, ids)
    lay = ref.lane_layout(b)
    _, d_veh = ref.project(sub_x, sub_y)
    lo, hi = np.quantile(d_veh, [0.002, 0.998])
    lay = lay[(lay["d_centre"] > lo - 2.0) & (lay["d_centre"] < hi + 2.0)].reset_index(drop=True)
    return ref, lay


def _oriented(ref: RoadReference, x: npt.ArrayLike, y: npt.ArrayLike, ids: npt.ArrayLike) -> RoadReference:
    """Return ``ref``, reversed if the vehicles move against its direction (median net displacement along ``s``)."""
    s, _ = ref.project(x, y)
    disp = pd.DataFrame({"id": ids, "s": s}).groupby("id")["s"].agg(lambda q: q.iloc[-1] - q.iloc[0])
    if np.median(disp) >= 0:
        return ref
    return RoadReference.from_samples(ref.x[::-1], ref.y[::-1], float(np.median(np.diff(ref.s))))


def layout_from_trajectories(
    s: npt.ArrayLike,
    d: npt.ArrayLike,
    bin_m: float = 25.0,
    bw: float = 0.35,
    min_share: float = 0.03,
    min_sep: float = 2.5,
) -> pd.DataFrame:
    """Estimate the lane centres per section from the vehicles alone, for sites without a map.

    Per ``bin_m`` section the peaks of a Gaussian kernel density of ``d`` are the lane centres; the boundaries lie
    halfway between neighbouring centres (outer lanes: half the median lane width, 3.6 m with a single lane).
    Sections with fewer than 50 points are skipped.

    Args:
        s: Longitudinal positions [m].
        d: Lateral positions [m], same length.
        bin_m: Section length [m].
        bw: Kernel bandwidth [m].
        min_share: Minimum share of the section's points within +-1 m of a peak.
        min_sep: Minimum distance between two centres [m] (the higher peak wins).

    Returns:
        One row per (section, lane) with the columns of ``RoadReference.lane_layout``: ``road`` ("est"),
        ``section``, ``lane`` (0 = rightmost, counted to the left), ``side``, ``type`` ("estimated"), ``width``
        [m], ``s_ref`` (section centre [m]), ``d_centre``, ``d_inner``, ``d_outer`` [m].
    """
    s, d = np.asarray(s, dtype=float), np.asarray(d, dtype=float)
    rows = []
    for k in np.unique((s // bin_m).astype(int)):
        m = (s // bin_m).astype(int) == k
        dd = d[m]
        if len(dd) < 50:
            continue
        grid = np.arange(dd.min() - 1, dd.max() + 1, 0.05)
        dens = np.exp(-0.5 * ((grid[:, None] - dd[None, :: max(len(dd) // 4000, 1)]) / bw) ** 2).sum(axis=1)
        dens /= dens.sum()
        pk: npt.NDArray[np.intp] | list[np.intp] = (
            np.flatnonzero((dens[1:-1] > dens[:-2]) & (dens[1:-1] >= dens[2:])) + 1
        )
        pk = [p for p in pk if dens[max(p - 20, 0) : p + 21].sum() >= min_share]
        cents: Any = []  # Any: list of centres, then the sorted array
        for p in sorted(pk, key=lambda p: -dens[p]):
            if all(abs(grid[p] - c) >= min_sep for c in cents):
                cents.append(grid[p])
        cents = np.sort(cents)
        if not len(cents):
            continue
        w = np.median(np.diff(cents)) if len(cents) > 1 else SINGLE_LANE_WIDTH_M
        edges = np.r_[cents[0] - w / 2, (cents[1:] + cents[:-1]) / 2, cents[-1] + w / 2]
        for i, c in enumerate(cents):
            rows.append({"road": "est", "section": int(k), "lane": i, "side": 1, "type": "estimated", "width": edges[i + 1] - edges[i],  # noqa: E501
                         "s_ref": (k + 0.5) * bin_m, "d_centre": c, "d_inner": edges[i + 1], "d_outer": edges[i]})  # fmt: skip  # noqa: E501
    return pd.DataFrame(rows)


def lane_tracks(layout: pd.DataFrame, bin_m: float = 10.0, link_m: float = 1.5, min_width: float = 0.5) -> pd.DataFrame:
    """Link the lanes of consecutive sections into tracks, one per physical lane.

    Per section of ``bin_m`` the lanes (median over duplicate map lanes less than 1 m apart in ``d``) are linked to
    the previous section's lanes by the nearest ``d`` within ``link_m``; unlinked lanes start a new track.

    Args:
        layout: Lane layout (``RoadReference.lane_layout`` or ``layout_from_trajectories`` columns).
        bin_m: Section length [m].
        link_m: Maximum lateral distance [m] to link a lane to a track of the previous section.
        min_width: Lanes narrower than this [m] are ignored.

    Returns:
        One row per (track, section) with ``track``, ``k`` (section index), ``s`` (section centre [m]), ``d`` [m],
        ``width`` [m] and ``type``.
    """
    lay = layout[layout["width"] > min_width].copy()
    lay["k"] = (lay["s_ref"] // bin_m).astype(int)
    sections: list[tuple[Any, pd.DataFrame]] = []  # Any: section index (groupby key)
    for k, g in lay.groupby("k"):
        g = g.sort_values("d_centre", ascending=False)
        # merge duplicates (overlapping roads) closer than 1 m
        grp = np.r_[0, np.cumsum(np.abs(np.diff(g["d_centre"].to_numpy())) > 1.0)]
        agg = g.assign(grp=grp).groupby("grp").agg(d=("d_centre", "median"), width=("width", "median"),
                                                   type=("type", lambda t: t.mode().iloc[0]))  # fmt: skip
        sections.append((k, agg.reset_index(drop=True)))
    prev: list[tuple[Any, int]]  # Any: lane centre d of the itertuples row
    rows, prev, nxt_id = [], [], 0
    for k, agg in sections:
        cur: list[tuple[Any, int]] = []
        used = set()
        r: Any  # Any: itertuples row (pandas-stubs type the fields as Scalar)
        for r in agg.itertuples():
            cand = [(abs(r.d - pd_), tid) for pd_, tid in prev if tid not in used and abs(r.d - pd_) <= link_m]
            if cand:
                tid = min(cand)[1]
            else:
                tid, nxt_id = nxt_id, nxt_id + 1
            used.add(tid)
            cur.append((r.d, tid))
            rows.append({"track": tid, "k": k, "s": (k + 0.5) * bin_m, "d": r.d, "width": r.width, "type": r.type})
        prev = cur
    return pd.DataFrame(rows)


def classify_site(
    tracks: pd.DataFrame,
    s_range: tuple[float, float],
    coverage: float = 0.9,
    taper_m: float = 2.0,
    occupancy: pd.DataFrame | None = None,
    empty_share: float = 0.05,
) -> dict[str, Any]:  # Any: class, evidence text, counts, track lists and positions
    """Identify the main lanes, the auxiliary lane and the ramp class of one direction (see module docstring).

    A track is a **main lane** if it covers at least ``coverage`` of the observed sections, is not of an exit type
    and is a through lane (``driving`` or ``estimated``) where the view begins. The **auxiliary lane** is, among the
    tracks right of the rightmost main lane and less than 5.5 m from it, the longest one.

    With ``occupancy`` (``track_occupancy``) a track counts as used in a section when it holds at least
    ``empty_share`` of its median occupancy over the sections where it is used; a track's start and end are then
    taken from its use, and a map lane that is empty where the view begins (e.g. a hatched area that later becomes an
    added lane) is not a main lane.

    Args:
        tracks: Lane tracks (``lane_tracks``).
        s_range: Observed section ``(s_min, s_max)`` [m] (the vehicles' 1-99 % range of ``s``).
        coverage: Minimum share of the observed sections a main lane covers.
        taper_m: Width [m] at the end below which the auxiliary lane counts as tapered.
        occupancy: Points per (track, section) (``track_occupancy``); None ignores the use of the lanes.
        empty_share: Share of a track's median occupancy below which it counts as unused in a section.

    Returns:
        A dict with ``class`` (``"acceleration_lane_drop"``, ``"lane_add"``, ``"weaving"``, ``"diverge"``,
        ``"no_auxiliary_lane"`` or ``"unclear"``) and ``evidence`` (text); with main lanes also ``n_main_lanes``,
        ``main_tracks`` (track IDs from the left) and ``d_main`` [m]; with an auxiliary lane also ``aux_track``,
        ``aux_s`` (start and end [m]) and ``aux_d`` [m].
    """
    lo, hi = s_range
    t = tracks[(tracks["s"] >= lo) & (tracks["s"] <= hi)]
    if occupancy is not None and len(occupancy):
        occ = occupancy.set_index(["track", "k"])["n"]
        ref_n = occupancy.groupby("track")["n"].median()
        n = np.array([occ.get((tr, k), 0) for tr, k in zip(t["track"], t["k"])])
        used = n >= empty_share * ref_n.reindex(t["track"]).fillna(np.inf).to_numpy()
        t = t[used | (t["type"] == "estimated")]
    n_sec = t["k"].nunique()
    if not n_sec:
        return {"class": "unclear", "evidence": "no lanes in the observed section"}
    stats = t.groupby("track").agg(n=("k", "nunique"), s0=("s", "min"), s1=("s", "max"), d=("d", "median"), d0=("d", "first"),  # noqa: E501
                                   d1=("d", "last"), w0=("width", "first"), w1=("width", "last"),
                                   types=("type", lambda x: ",".join(sorted(set(x)))))  # fmt: skip
    k0 = sorted(t["k"].unique())[: max(3, n_sec // 10)]  # the first sections of the view
    first_type = t[t["k"].isin(k0)].groupby("track")["type"].agg(lambda x: x.mode().iloc[0])
    stats["first_type"] = first_type.reindex(stats.index).fillna("")
    # a main lane runs through the view and is a through lane where the view begins (a ramp lane that later becomes a
    # through lane is a lane gain, not a main lane)
    is_main = (
        (stats["n"] >= coverage * n_sec)
        & ~stats["types"].str.contains("offRamp|exit")
        & stats["first_type"].isin(["driving", "estimated"])
    )
    main = stats[is_main].sort_values("d", ascending=False)
    if main.empty:
        return {"class": "unclear", "evidence": "no continuous main lane"}
    d_right = float(main["d"].min())
    others = stats.drop(index=main.index)
    right = others[others["d"] < d_right - 1.0]
    out = {"n_main_lanes": int(len(main)), "main_tracks": main.index.tolist(), "d_main": main["d"].round(2).tolist()}
    if right.empty:
        out.update({"class": "no_auxiliary_lane", "evidence": f"{len(main)} main lanes, nothing to their right"})
        return out
    # the auxiliary lane: the right track closest to the rightmost main lane, weighted by its length
    right = right.assign(gap=d_right - right["d"], length=right["s1"] - right["s0"])
    adj = right[right["gap"] < 5.5]
    if adj.empty:
        out.update({"class": "unclear", "evidence": "right tracks far from the main lanes"})
        return out
    aux = adj.sort_values(["length"], ascending=False).iloc[0]
    ends_in_view = aux["s1"] < hi - 2 * (t["s"].diff().median() or 10.0)
    starts_in_view = aux["s0"] > lo + 2 * (t["s"].diff().median() or 10.0)
    from_ramp = "onRamp" in aux["types"] or "entry" in aux["types"] or (aux["d0"] < aux["d1"] - 2.0) or starts_in_view
    taper = (aux["w1"] <= taper_m or "onRamp" in aux["types"]) and ends_in_view  # a taper in view
    leaves = ("offRamp" in aux["types"] or "exit" in aux["types"]) and (aux["d1"] < aux["d0"] - 2.0 or ends_in_view)
    n_main_down = int((t[t["k"] == t["k"].max()]["d"] > aux["d"] + 1.0).sum())
    if "onRamp" not in aux["types"] and ("offRamp" in aux["types"] or "exit" in aux["types"]):
        cls = "diverge"
    elif from_ramp and ends_in_view and taper and not leaves:
        cls = "acceleration_lane_drop"
    elif from_ramp and leaves:
        cls = "weaving"
    elif from_ramp and not ends_in_view:
        cls = "lane_add" if n_main_down > len(main) or "driving" in aux["types"] else "unclear"
    else:
        cls = "unclear"
    out.update({"class": cls, "aux_track": int(aux.name),  # type: ignore[call-overload]  # pandas-stubs: name is Hashable
                "aux_s": (float(aux["s0"]), float(aux["s1"])), "aux_d": float(aux["d"]),  # noqa: E501
                "evidence": f"aux lane {aux['types']} from s={aux['s0']:.0f} to {aux['s1']:.0f} m (view {lo:.0f}-{hi:.0f}), width at the end "  # noqa: E501
                            f"{aux['w1']:.1f} m, d {aux['d0']:.1f} -> {aux['d1']:.1f} m; {len(main)} main lanes"})  # fmt: skip  # noqa: E501
    return out


def _section_arrays(
    tracks: pd.DataFrame,
) -> tuple[npt.NDArray[np.int_], float, FloatArray, npt.NDArray[np.int_], FloatArray]:
    """Return the lane tracks as per-section arrays (lanes sorted from the left).

    Args:
        tracks: Lane tracks (``lane_tracks``).

    Returns:
        ``(secs, bin_m, centres, track_ids, widths)``: the sorted section indices, the section length [m] (10 m with
        a single section), and per section and lane slot the centre ``d`` [m] (NaN if unused), the track ID (-1)
        and the width [m] (0).
    """
    secs = np.sort(tracks["k"].unique())
    bin_m = float(np.median(np.diff(np.sort(tracks["s"].unique())))) if len(secs) > 1 else 10.0
    width = int(tracks.groupby("k").size().max())
    C = np.full((len(secs), width), np.nan)
    T = np.full((len(secs), width), -1)
    W = np.zeros((len(secs), width))
    for i, (_, g) in enumerate(tracks.groupby("k")):
        g = g.sort_values("d", ascending=False)
        C[i, : len(g)] = g["d"].to_numpy()
        T[i, : len(g)] = g["track"].to_numpy()
        W[i, : len(g)] = g["width"].to_numpy()
    return secs, bin_m, C, T, W


def nearest_track(
    s: npt.ArrayLike, d: npt.ArrayLike, tracks: pd.DataFrame
) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.int_], FloatArray]:
    """Return per point the nearest lane track of its section.

    Points beyond the last section use the last one, points before the first section the first one.

    Args:
        s: Longitudinal positions [m].
        d: Lateral positions [m], same length.
        tracks: Lane tracks (``lane_tracks``).

    Returns:
        ``(track_id, k, to_boundary)``: the nearest track (-1 if farther than half its width + 0.5 m), the section
        index and the distance [m] to the nearest boundary between neighbouring lanes (inf with a single lane).
    """
    s, d = np.asarray(s, dtype=float), np.asarray(d, dtype=float)
    secs, bin_m, C, T, W = _section_arrays(tracks)
    ki = np.clip(np.searchsorted(secs, (s // bin_m).astype(int)), 0, len(secs) - 1)
    dist = np.abs(C[ki] - d[:, None])
    j = np.argmin(np.where(np.isnan(dist), np.inf, dist), axis=1)
    rows = np.arange(len(s))
    tid = T[ki, j].copy()
    tid[dist[rows, j] > 0.5 * W[ki, j] + 0.5] = -1
    if C.shape[1] > 1:
        mids = (C[:, 1:] + C[:, :-1]) / 2
        bd = np.abs(mids[ki] - d[:, None])
        to_bnd = np.min(np.where(np.isnan(bd), np.inf, bd), axis=1)
    else:
        to_bnd = np.full(len(s), np.inf)
    return tid, secs[ki], to_bnd


def track_occupancy(s: npt.ArrayLike, d: npt.ArrayLike, tracks: pd.DataFrame) -> pd.DataFrame:
    """Count the vehicle points per (track, section): which lanes are actually used where.

    Args:
        s: Longitudinal positions [m].
        d: Lateral positions [m], same length.
        tracks: Lane tracks (``lane_tracks``).

    Returns:
        Columns ``track``, ``k`` (section index) and ``n`` (number of points); points outside every track are left
        out.
    """
    tid, k, _ = nearest_track(s, d, tracks)
    m = tid >= 0
    return pd.DataFrame({"track": tid[m], "k": k[m]}).groupby(["track", "k"]).size().rename("n").reset_index()


def assign_lanes_geometric(
    s: npt.ArrayLike,
    d: npt.ArrayLike,
    tracks: pd.DataFrame,
    site: Mapping[str, Any],  # Any: values of the classify_site dict
    ids: npt.ArrayLike | None = None,
    hysteresis_m: float = 0.3,
) -> npt.NDArray[np.int_]:
    """Return the lane per point in the pipeline convention from the lane tracks and the site classification.

    Main lanes are numbered 1 (rightmost) upwards, 0 is the auxiliary lane, -1 elsewhere (other ramps, shoulders,
    outside a lane). Per point the nearest lane centre of its section decides (``nearest_track``).

    Args:
        s: Longitudinal positions [m].
        d: Lateral positions [m], same length.
        tracks: Lane tracks (``lane_tracks``).
        site: Classification of the direction (``classify_site``); uses ``main_tracks`` and ``aux_track``.
        ids: Vehicle ID per point (points in time order per vehicle) for the hysteresis; None disables it.
        hysteresis_m: A point within this distance [m] of the boundary between two lanes keeps the lane of the
            previous point of the same vehicle; 0 disables it.

    Returns:
        Lane per point.
    """
    main = site.get("main_tracks", [])
    med_d = tracks.groupby("track")["d"].median()
    code = {tid: len(main) - i for i, tid in enumerate(sorted(main, key=lambda t: -med_d[t]))}
    if site.get("aux_track") is not None:
        code[site["aux_track"]] = 0
    tid, _, to_bnd = nearest_track(s, d, tracks)
    lane = np.array([code.get(t, -1) for t in tid], dtype=int)
    if ids is not None and hysteresis_m > 0:
        lane_s = pd.Series(np.where(to_bnd < hysteresis_m, np.nan, lane), dtype=float)
        lane_s = lane_s.groupby(pd.Series(ids).to_numpy()).ffill()
        lane = np.where(lane_s.isna(), lane, lane_s).astype(int)
    return lane


def check_labels(
    s: npt.ArrayLike,
    d: npt.ArrayLike,
    labels: npt.ArrayLike,
    bin_m: float = 50.0,
    min_n: int = 200,
    split_m: float = 2.5,
) -> pd.DataFrame:
    """Check provider lane labels against the lateral geometry.

    A label **covers two lanes** in a section when the density of ``d`` has two peaks, each holding at least 15 %
    of the label's points there, at least ``split_m`` apart (``layout_from_trajectories``); two labels **describe
    one lane** when their medians differ by less than 1 m in the same section.

    Args:
        s: Longitudinal positions [m].
        d: Lateral positions [m], same length.
        labels: Provider lane label per point.
        bin_m: Section length [m].
        min_n: Minimum number of points of a label in a section to check it.
        split_m: Minimum distance [m] between the two peaks of a bimodal label.

    Returns:
        One row per checked (section, label) with ``k`` (section index), ``label``, ``n``, ``median`` [m],
        ``spread`` (p5-p95 range [m]), ``bimodal`` and ``same_as`` (the next label to the left with a median less
        than 1 m away, or empty); empty without columns if no label has ``min_n`` points in a section.
    """
    s, d, labels = np.asarray(s, dtype=float), np.asarray(d, dtype=float), np.asarray(labels)
    df = pd.DataFrame({"k": (s // bin_m).astype(int), "d": d, "label": labels})
    rows = []
    for (k, lab), g in df.groupby(["k", "label"]):
        if len(g) < min_n:
            continue
        q5, q95 = np.quantile(g["d"], [0.05, 0.95])
        lay = layout_from_trajectories(np.zeros(len(g)), g["d"].to_numpy(), bin_m=1.0, min_share=0.15, min_sep=split_m)
        rows.append({"k": int(k), "label": lab,  # type: ignore[call-overload]  # pandas-stubs: groupby key is Hashable
                     "n": len(g), "median": float(g["d"].median()), "spread": float(q95 - q5),  # noqa: E501
                     "bimodal": bool(len(lay) >= 2)})  # fmt: skip
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["same_as"] = ""
    for k, g in out.groupby("k"):
        g = g.sort_values("median")
        close = np.abs(np.diff(g["median"].to_numpy())) < 1.0
        for i in np.flatnonzero(close):
            out.loc[g.index[i], "same_as"] = str(g["label"].iloc[i + 1])  # type: ignore[call-overload]  # pandas-stubs: Index[np.intp]
    return out


def opendrive_site_geometry(
    boundaries: pd.DataFrame,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    ids: npt.ArrayLike,
    offset: tuple[float, float] = (0.0, 0.0),
    bin_m: float = 10.0,
) -> dict[str, Any]:  # Any: reference, tables, the classification dict and a range
    """Derive reference, layout, lane tracks and classification of one travel direction from an OpenDRIVE map.

    Args:
        boundaries: OpenDRIVE lane boundaries (see ``direction_reference``).
        x: Vehicle x positions of the direction [m] in the map frame (map = UTM minus ``offset``).
        y: Vehicle y positions [m], same length.
        ids: Vehicle ID per point.
        offset: ``(x, y)`` offset [m] of the map frame against UTM.
        bin_m: Section length of the lane tracks [m].

    Returns:
        A dict with ``reference`` (``RoadReference`` shifted back by ``offset``, i.e. in UTM), ``layout`` (in the
        Frenet frame), ``tracks`` (``lane_tracks``), ``site`` (``classify_site``) and ``s_range`` (the vehicles'
        1-99 % range of ``s`` [m]).
    """
    ref, lay = direction_reference(boundaries, x, y, ids)
    s, _ = ref.project(x, y)
    s_range = (float(np.quantile(s, 0.01)), float(np.quantile(s, 0.99)))
    tracks = lane_tracks(lay, bin_m=bin_m)
    _, d = ref.project(x, y)
    site = classify_site(tracks, s_range, occupancy=track_occupancy(s, d, tracks))
    ref_utm = RoadReference(ref.s, ref.x + offset[0], ref.y + offset[1], ref.hdg, ref.kappa)
    return {"reference": ref_utm, "layout": lay, "tracks": tracks, "site": site, "s_range": s_range}


assign_lanes = assign_lanes_geometric  # alias for code that predates the rename; not public

__all__ = [
    "DRIVABLE",
    "SINGLE_LANE_WIDTH_M",
    "assign_lanes_geometric",
    "check_labels",
    "classify_site",
    "direction_reference",
    "lane_tracks",
    "layout_from_trajectories",
    "nearest_track",
    "opendrive_site_geometry",
    "track_occupancy",
]
