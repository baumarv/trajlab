# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Assign lanes from sources other than the pipeline: a lanelet map (INTERACTION ZS) and a two-to-one lane drop (MONA).

Same lane sources as the earlier field merge tables; the site parameters (lane chains, map file, drop thresholds)
come from the site files (``trajlab/sites``).

Lane convention: 0 = auxiliary or ramp lane (the ending lane of a lane drop), 1 = rightmost main lane (the continuing
lane), -1 = not assigned.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab import conventions as C
from trajlab.typing import TrackFrame


def lanelet_polygons(map_path: str | Path) -> tuple[list[int], list[Any]]:  # Any: shapely Polygon (untyped)
    """Read the lanelets of a Lanelet2 ``.osm_xy`` map as polygons in the coordinates of the track files.

    Args:
        map_path: Path of the ``.osm_xy`` map.

    Returns:
        ``(ids, polygons)``: the lanelet relation IDs and one shapely ``Polygon`` per lanelet (left boundary
        followed by the reversed right boundary, ``buffer(0)``-repaired), in the same order.
    """
    from shapely.geometry import Polygon

    root = ET.parse(map_path).getroot()
    nodes = {n.get("id"): (float(n.get("x")), float(n.get("y"))) for n in root.iter("node")}  # type: ignore[arg-type]  # attributes exist in Lanelet2 maps
    ways = {w.get("id"): [nodes[nd.get("ref")] for nd in w.iter("nd")] for w in root.iter("way")}
    ids, polys = [], []
    for rel in root.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
        if tags.get("type") != "lanelet":
            continue
        member = {m.get("role"): m.get("ref") for m in rel.iter("member")}
        left, right = ways[member["left"]], ways[member["right"]]
        # the map draws some boundaries against the direction of their partner: orient right like left
        if np.hypot(*np.subtract(left[0], right[0])) > np.hypot(*np.subtract(left[0], right[-1])):
            right = right[::-1]
        ids.append(int(rel.get("id")))  # type: ignore[arg-type]  # relations always carry an id
        polys.append(Polygon(left + right[::-1]).buffer(0))
    return ids, polys


def map_lanes(
    out: TrackFrame,
    track_file: str | Path,
    map_path: str | Path,
    lane_chains: Mapping[Any, Mapping[int, Sequence[int]]],  # Any: direction key as in the site file
    base_timestamp: pd.Timestamp,
) -> npt.NDArray[np.int_]:
    """Return the lane of each row of a pipeline output from a lanelet map.

    Each sample is located by its position in the INTERACTION track file (matched on ``track_id`` and
    ``timestamp_ms``); the lanelet it lies in gives the lane of that lanelet's chain. The lanelets of the two
    carriageways are disjoint, so the lane does not depend on the unit's direction (``orientation`` flips between
    track files).

    Args:
        out: Pipeline output with ``id`` (the INTERACTION ``track_id``) and ``datum``.
        track_file: INTERACTION track CSV with ``track_id``, ``timestamp_ms``, ``x``, ``y``.
        map_path: Lanelet2 ``.osm_xy`` map of the site.
        lane_chains: Per direction ``{lane: [lanelet IDs]}``.
        base_timestamp: Time stamp of ``timestamp_ms = 0`` in ``datum``.

    Returns:
        Lane per row of ``out``; -1 where the sample is missing from the track file, lies off the carriageway or in
        a lanelet of no chain.
    """
    import shapely

    raw = pd.read_csv(track_file, usecols=["track_id", "timestamp_ms", "x", "y"])
    ids, polys = lanelet_polygons(map_path)
    role = {int(ll): int(lane) for lanes in lane_chains.values() for lane, lls in lanes.items() for ll in lls}
    ms = ((pd.to_datetime(out[C.TIME]) - base_timestamp) / pd.Timedelta(milliseconds=1)).round().astype(np.int64)
    key = pd.DataFrame({"track_id": out[C.ID].astype(np.int64).to_numpy(), "timestamp_ms": ms.to_numpy()})
    xy = key.merge(raw, on=["track_id", "timestamp_ms"], how="left")
    lanes = np.full(len(out), -1, dtype=int)
    ok = xy["x"].notna().to_numpy()
    hit = shapely.STRtree(polys).query(shapely.points(xy.loc[ok, "x"], xy.loc[ok, "y"]), predicate="within")
    rows = np.flatnonzero(ok)[hit[0]]
    lanes[rows] = [role.get(ids[j], -1) for j in hit[1]]
    return lanes


def lane_drop_lanes(
    out: TrackFrame, bin_m: float = 5.0, min_separation_m: float = 2.0, min_share: float = 0.1
) -> npt.NDArray[np.int_]:
    """Return the lanes of a two-to-one lane drop from the lateral position.

    Upstream of the drop each ``bin_m`` bin holds two lane centres (1-D two-means), downstream one. The lane whose
    centre lies farther from the single downstream lane is the ending one (0), the other the continuing one (1);
    downstream all samples are lane 1. The boundary between the two lanes is the rolling median (5 bins) of the
    midpoints of the two centres.

    Args:
        out: Samples with ``pos_lon`` [m] and ``pos_lat`` [m].
        bin_m: Bin length along ``pos_lon`` [m]; bins with fewer than 200 samples are skipped.
        min_separation_m: Minimum distance [m] of the two centres for a bin to hold two lanes.
        min_share: Minimum share of the smaller of the two clusters for a bin to hold two lanes.

    Returns:
        Lane per row of ``out`` (0, 1, or -1 where nothing could be assigned, e.g. all rows if no drop is found).
    """
    x, y = out[C.POS_LON].to_numpy(dtype=float), out[C.POS_LAT].to_numpy(dtype=float)
    bins = np.floor(x / bin_m).astype(int)
    rows = []
    for b in np.unique(bins):
        v = y[bins == b]
        if len(v) < 200:
            continue
        lo, hi = np.percentile(v, 25), np.percentile(v, 75)
        for _ in range(20):  # two-means in one dimension
            split = 0.5 * (lo + hi)
            a, c = v[v <= split], v[v > split]
            if len(a) == 0 or len(c) == 0:
                break
            lo, hi = a.mean(), c.mean()
        share = min((v <= split).mean(), (v > split).mean())
        two = (hi - lo) >= min_separation_m and share >= min_share
        rows.append((b, two, lo, hi, float(np.median(v))))
    lanes = np.full(len(x), -1, dtype=int)
    if not rows:
        return lanes
    tab = pd.DataFrame(rows, columns=["bin", "two", "lo", "hi", "median"]).set_index("bin")
    single, double = tab[~tab["two"]], tab[tab["two"]]
    if double.empty or single.empty:
        return lanes
    last_two = int(double.index.max())
    downstream = single[single.index > last_two]
    if downstream.empty:
        return lanes
    centre = float(downstream["median"].median())
    ending_high = abs(double["hi"].median() - centre) > abs(double["lo"].median() - centre)
    boundary = (0.5 * (double["lo"] + double["hi"])).rolling(5, center=True, min_periods=1).median()
    boundary = boundary.reindex(range(int(tab.index.min()), last_two + 1)).interpolate().bfill().ffill()
    x_drop = (last_two + 1) * bin_m
    up = x < x_drop
    edge = boundary.reindex(bins[up]).to_numpy()
    above = y[up] > edge
    lanes[up] = np.where(np.isnan(edge), -1, np.where(above == ending_high, 0, 1))
    lanes[~up] = 1
    return lanes
