# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""AUTOMATUM reader (planar UTM; lane ground truth from the provider lanes and the OpenDRIVE lane types).

Main functions: ``read_automatum`` and ``automatum_lane_types``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import _planar_frame, canonical_class

logger = logging.getLogger(__name__)

#: OpenDRIVE lane types counted as main lanes and as auxiliary (ramp) lanes.
AUTOMATUM_MAIN, AUTOMATUM_AUX = ("driving",), ("onramp", "offramp", "entry", "exit")
#: Time of recording time 0: the recordings give the time since their start only, so a fixed placeholder date keeps
#: the timestamps reproducible.
AUTOMATUM_BASE_TIMESTAMP = pd.Timestamp("2022-01-01")
#: Frame rate of the Automatum recordings [Hz].
AUTOMATUM_FRAME_RATE = 29.97


def automatum_lane_types(xodr: Path | str) -> dict[tuple[int, int], int]:
    """Map the lanes of an OpenDRIVE file to lane labels in the pipeline convention.

    ``driving`` lanes are main lanes, numbered per road and side from the right of their direction of travel (the
    largest ``|id|`` of the road and side is 1); ramp lanes (``AUTOMATUM_AUX``) are 0, all others -1. The centre
    lane (id 0) is left out.

    Args:
        xodr: OpenDRIVE file (``staticWorld.xodr``).

    Returns:
        Dict ``(road_id, lane_id) -> lane label``.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(xodr).getroot()
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    out = {}
    for road in root.iter(ns + "road"):
        rid = int(cast(str, road.get("id")))
        types = {}
        for lane in road.iter(ns + "lane"):
            lid = int(cast(str, lane.get("id")))
            if lid != 0:
                types[lid] = (lane.get("type") or "").lower()
        for side in (-1, 1):
            main = sorted(
                (abs(i) for i, ty in types.items() if np.sign(i) == side and ty in AUTOMATUM_MAIN), reverse=True
            )
            for i, ty in types.items():
                if np.sign(i) != side:
                    continue
                out[(rid, i)] = main.index(abs(i)) + 1 if ty in AUTOMATUM_MAIN else (0 if ty in AUTOMATUM_AUX else -1)
    return out


def read_automatum(
    site_dir: Path | str,
    time_window_s: tuple[float, float] | None = None,
    base_timestamp: pd.Timestamp = AUTOMATUM_BASE_TIMESTAMP,
    cache_dir: Path | str | None = None,
) -> gpd.GeoDataFrame:
    """Read one Automatum recording (``dynamicWorld.json`` + ``staticWorld.xodr`` in ``site_dir``), planar UTM.

    The JSON (1.5-3.6 GB) is loaded completely (about 10 s and 10-30 GB of memory). Positions ``x_vec``/``y_vec``
    are relative to the ``UTM-ReferencePoint``; the dataset's kinematics are not used. ``lane_gt`` from the
    provider's ``lane_id_vec`` / ``road_id_vec`` and the lane types of the OpenDRIVE map (``automatum_lane_types``;
    -1 where the map is missing or the provider gives no lane).

    Args:
        site_dir: Folder of one recording.
        time_window_s: Optional ``(t0, t1)`` [s] of the recording time (``t0 <= t < t1``).
        base_timestamp: Timestamp of recording time 0.
        cache_dir: If given, the parsed recording (whole, without ``time_window_s``) is kept as
            ``<cache_dir>/<folder>_raw.parquet`` and read from there the next time (the JSON costs 10-30 GB of
            memory). Defaults to None.

    Returns:
        Planar ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of ``docs/readers.md``) in
        EPSG:326xx of the UTM zone of the reference point (default zone 32); ``id`` is the object index. Further
        columns: ``uuid``, ``utm_x`` / ``utm_y`` [m] and ``road_provider``. ``attrs["frame_rate"] = 29.97``.
    """
    import json

    site = Path(site_dir)
    if cache_dir is not None:
        return _read_automatum_cached(site, Path(cache_dir), time_window_s, base_timestamp)
    with open(site / "dynamicWorld.json", encoding="utf-8") as f:
        world = json.load(f)
    ref = [s.strip() for s in str(world.get("UTM-ReferencePoint", "0, 0, U, 32")).split(",")]
    origin = (float(ref[0]), float(ref[1]))
    zone = int(ref[3]) if len(ref) > 3 else 32
    lane_map = automatum_lane_types(site / "staticWorld.xodr") if (site / "staticWorld.xodr").exists() else {}
    df = _automatum_objects(world["objects"], lane_map, origin, time_window_s)
    del world
    df[C.TIME] = base_timestamp + pd.to_timedelta(df.pop("t"), unit="s")
    df[C.CLASS] = [canonical_class(c) for c in df[C.CLASS_PROVIDER]]
    x, y = df.pop("x").to_numpy(), df.pop("y").to_numpy()
    df[C.UTM_X], df[C.UTM_Y] = x, y
    crs = f"EPSG:{32600 + zone}"
    return _planar_frame(df, x, y, "Automatum", crs=crs, attrs={"frame_rate": AUTOMATUM_FRAME_RATE})


def _read_automatum_cached(
    site: Path, cache_dir: Path, time_window_s: tuple[float, float] | None, base_timestamp: pd.Timestamp
) -> gpd.GeoDataFrame:
    """Read a recording from its parquet cache, writing the cache first if it does not exist (``read_automatum``).

    Args:
        site: Folder of one recording.
        cache_dir: Folder of the cache file ``<site name>_raw.parquet``.
        time_window_s: Optional ``(t0, t1)`` [s] of the recording time (``t0 <= t < t1``), applied after reading.
        base_timestamp: Timestamp of recording time 0.

    Returns:
        The ``read_automatum`` frame of the whole recording, cut to ``time_window_s``.
    """
    cached = cache_dir / f"{site.name}_raw.parquet"
    if cached.exists():
        gdf = gpd.read_parquet(cached)
    else:
        gdf = read_automatum(site, None, base_timestamp)
        cached.parent.mkdir(parents=True, exist_ok=True)
        attrs, gdf.attrs = dict(gdf.attrs), {}
        gdf.to_parquet(cached)
        gdf.attrs = attrs
    gdf.attrs.setdefault("frame_rate", AUTOMATUM_FRAME_RATE)
    if time_window_s is not None:
        t = (gdf[C.TIME] - base_timestamp).dt.total_seconds()
        gdf = gdf[(t >= time_window_s[0]) & (t < time_window_s[1])]
    return gdf


def _automatum_objects(
    objects: Sequence[Mapping[str, Any]],
    lane_map: Mapping[tuple[int, int], int],
    origin: tuple[float, float],
    time_window_s: tuple[float, float] | None,
) -> pd.DataFrame:
    """Return one row per object and time step of the ``objects`` of ``dynamicWorld.json``.

    Args:
        objects: The ``objects`` list of the JSON.
        lane_map: ``(road_id, lane_id) -> lane label`` (``automatum_lane_types``; empty without a map).
        origin: ``UTM-ReferencePoint`` (easting, northing) [m] added to ``x_vec`` / ``y_vec``.
        time_window_s: Optional ``(t0, t1)`` [s] of the recording time (``t0 <= t < t1``).

    Returns:
        Rows with ``id`` (object index), ``uuid``, ``t`` [s], ``x`` / ``y`` (UTM [m]), ``class_provider``,
        ``length`` / ``width`` [m], ``lane_provider``, ``road_provider`` and ``lane_gt``.
    """
    e0, n0 = origin
    parts = []
    for k, ob in enumerate(objects):
        t = np.asarray(ob["time"], dtype=float)
        sel = np.ones(len(t), dtype=bool) if time_window_s is None else (t >= time_window_s[0]) & (t < time_window_s[1])
        if not sel.any():
            continue
        lane = np.asarray(ob.get("lane_id_vec", [np.nan] * len(t)), dtype=float)[sel]
        road = np.asarray(ob.get("road_id_vec", [np.nan] * len(t)), dtype=float)[sel]
        gt = [
            lane_map.get((int(r), int(la)), -1) if np.isfinite(r) and np.isfinite(la) else -1
            for r, la in zip(road, lane)
        ]
        parts.append(
            pd.DataFrame(
                {
                    C.ID: k,
                    "uuid": ob["UUID"],
                    "t": t[sel],
                    "x": np.asarray(ob["x_vec"], dtype=float)[sel] + e0,
                    "y": np.asarray(ob["y_vec"], dtype=float)[sel] + n0,
                    C.CLASS_PROVIDER: ob["objType"],
                    C.LENGTH: float(ob["length"]),
                    C.WIDTH: float(ob["width"]),
                    C.LANE_PROVIDER: lane,
                    "road_provider": road,
                    C.LANE_GT: gt,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)
