# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Synthetic example data: a two-direction motorway with heavy goods vehicles and a camera hand-over.

The example mimics the structure of drone recordings that the pipeline was built for, without any
real data: a gently curved six-lane motorway section (three lanes per direction, 3.75 m wide) in
EPSG:25832, cars and heavy goods vehicles (HGVs), lane changes, short lateral excursions, position
noise, and two camera views that meet at the middle of the section. Two effects of real recordings
are reproduced on purpose:

* **Perspective offset of tall vehicles.** Detections give the centre of the *top* of a bounding box,
  so HGV positions are displaced laterally; the displacement differs between camera views. Here it is
  a constant world offset per view (``hgv_offsets_m``), which is what
  ``perspective.correction = "class_offset_empirical_view"`` estimates.
* **Fragmentation at the camera hand-over.** A share of the tracks is cut at the hand-over and continues
  under a new ID after a short gap, which is what the stitching step joins.

The generator is deterministic for a given ``seed``.

Example::

    import trajlab

    raw = trajlab.examples.synthetic_motorway()
    ref_east, ref_west = trajlab.estimate_ref_lines(raw)
    out = trajlab.run_pipeline(raw[raw["orientation"] > 0], ref_east)
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab.typing import FloatArray

__all__ = [
    "CLASS_LENGTH",
    "LANE_SPEED",
    "LANE_WIDTH",
    "MEDIAN_HALF_WIDTH",
    "ORIGIN",
    "T0",
    "synthetic_motorway",
    "synthetic_motorway_with_truth",
]

#: Start of the synthetic road centre line in EPSG:25832 [m]; an arbitrary round origin, not a real site.
ORIGIN = (500000.0, 5000000.0)
#: Timestamp of the first frame.
T0 = pd.Timestamp("2024-01-01 08:00:00")
#: Lane width [m] and half width of the median [m].
LANE_WIDTH = 3.75
MEDIAN_HALF_WIDTH = 2.0
#: Vehicle length per class [m].
CLASS_LENGTH = {"Car": 4.5, "Heavy Vehicle": 12.0}
#: Speed per lane [m/s]; all vehicles of a lane share it (no in-lane overtaking).
LANE_SPEED = {1: 24.0, 2: 30.0, 3: 35.0}


def _centre(s: FloatArray, radius: float) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return the centre line of a circular arc starting at ``ORIGIN`` heading east, curving to the left.

    Args:
        s: Arc lengths [m].
        radius: Arc radius [m].

    Returns:
        ``x`` and ``y`` [m] of the centre line and the unit normal ``nx``, ``ny`` to the left of +s.
    """
    phi = s / radius
    x = ORIGIN[0] + radius * np.sin(phi)
    y = ORIGIN[1] + radius * (1.0 - np.cos(phi))
    nx, ny = -np.sin(phi), np.cos(phi)  # unit normal to the left of +s (north at s = 0)
    return x, y, nx, ny


def _lane_offset(lane: float, direction: int) -> float:
    """Return the signed offset [m] of a lane centre from the centre line, along the left normal of +s.

    Lane 1 is the rightmost lane in the direction of travel. Eastbound (+1) lanes lie to the right of
    the centre line (negative offsets), westbound (-1) lanes to the left.

    Args:
        lane: Lane, fractional during a lane change.
        direction: +1 eastbound, -1 westbound.

    Returns:
        The offset [m].
    """
    dist = MEDIAN_HALF_WIDTH + (3.0 - lane) * LANE_WIDTH + LANE_WIDTH / 2.0
    return -dist if direction > 0 else dist


def synthetic_motorway(
    duration_s: float = 40.0,
    road_length_m: float = 1000.0,
    fps: float = 10.0,
    flow_veh_h_per_lane: float = 900.0,
    hgv_share: float = 0.3,
    hgv_offsets_m: Sequence[float] = (0.4, 1.5),
    fragment_share: float = 0.15,
    noise_std_m: float = 0.05,
    radius_m: float = 4000.0,
    seed: int = 0,
) -> gpd.GeoDataFrame:
    """Generate the synthetic two-direction example.

    :func:`synthetic_motorway_with_truth` returns the same data together with the true lane per sample.

    Args:
        duration_s: Recording duration [s].
        road_length_m: Length of the observed section [m].
        fps: Sampling rate [Hz].
        flow_veh_h_per_lane: Mean flow per lane [veh/h] (exponential headways, at least 1.5 s).
        hgv_share: Share of HGVs among the vehicles entering lane 1 [-], 0 … 1 (lane 2 gets a quarter of that
            share, lane 3 none).
        hgv_offsets_m: Perspective offset of HGV positions per camera view [m], along the left normal of the
            eastbound direction (view 1 = first half of the section, view 2 = second half).
        fragment_share: Share of the tracks that are cut at the camera hand-over [-], 0 … 1 (gap of about 1 s, new
            ID after it).
        noise_std_m: Standard deviation of the position noise [m].
        radius_m: Radius of the road's circular arc [m].
        seed: Seed of the random generator.

    Returns:
        One row per vehicle and frame in EPSG:25832 with ``id``, ``datum``, ``class``, ``length`` [m],
        ``orientation`` (+1 eastbound, -1 westbound), ``vel`` [km/h], ``utm_x``, ``utm_y`` [m], ``time_sec``
        [s] and point ``geometry``; ``attrs["hand_over_s"]`` is the hand-over position [m].
    """
    gdf, _ = synthetic_motorway_with_truth(
        duration_s=duration_s,
        road_length_m=road_length_m,
        fps=fps,
        flow_veh_h_per_lane=flow_veh_h_per_lane,
        hgv_share=hgv_share,
        hgv_offsets_m=hgv_offsets_m,
        fragment_share=fragment_share,
        noise_std_m=noise_std_m,
        radius_m=radius_m,
        seed=seed,
    )
    return gdf


def synthetic_motorway_with_truth(
    duration_s: float = 40.0,
    road_length_m: float = 1000.0,
    fps: float = 10.0,
    flow_veh_h_per_lane: float = 900.0,
    hgv_share: float = 0.3,
    hgv_offsets_m: Sequence[float] = (0.4, 1.5),
    fragment_share: float = 0.15,
    noise_std_m: float = 0.05,
    radius_m: float = 4000.0,
    seed: int = 0,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Generate the synthetic two-direction example together with the true lane per sample.

    Args:
        duration_s: Recording duration [s].
        road_length_m: Length of the observed section [m].
        fps: Sampling rate [Hz].
        flow_veh_h_per_lane: Mean flow per lane [veh/h] (exponential headways, at least 1.5 s).
        hgv_share: Share of HGVs among the vehicles entering lane 1 [-], 0 … 1 (lane 2 gets a quarter of that
            share, lane 3 none).
        hgv_offsets_m: Perspective offset of HGV positions per camera view [m], along the left normal of the
            eastbound direction (view 1 = first half of the section, view 2 = second half).
        fragment_share: Share of the tracks that are cut at the camera hand-over [-], 0 … 1 (gap of about 1 s, new
            ID after it).
        noise_std_m: Standard deviation of the position noise [m].
        radius_m: Radius of the road's circular arc [m].
        seed: Seed of the random generator.

    Returns:
        A tuple ``(gdf, truth)``: ``gdf`` as returned by :func:`synthetic_motorway`, ``truth`` the true lane per
        sample (``id``, ``datum``, ``lane``, ``s`` [m]).
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    t = np.arange(0.0, duration_s + 1e-9, dt)
    hand_over = road_length_m / 2.0
    rows, truth = [], []
    next_id = 1
    for direction in (1, -1):
        for lane in (1, 2, 3):
            v_lane = LANE_SPEED[lane]
            # arrivals at the upstream end, starting early enough that the road is full at t = 0
            t_arr = -road_length_m / v_lane
            while t_arr < duration_s:
                t_arr += max(1.5, rng.exponential(3600.0 / flow_veh_h_per_lane))
                p_hgv = {1: hgv_share, 2: hgv_share / 4.0, 3: 0.0}[lane]
                vclass = "Heavy Vehicle" if rng.random() < p_hgv else "Car"
                s_up = (t - t_arr) * v_lane  # distance travelled since the upstream end
                lat = np.full(t.shape, float(lane))
                # some cars change lanes (cosine profile over 5 s), adopting the target lane's speed
                if vclass == "Car" and rng.random() < 0.2:
                    target = lane + 1 if lane < 3 else 2
                    t_lc = t_arr + rng.uniform(5.0, 0.8 * road_length_m / v_lane)
                    tau = np.clip((t - t_lc) / 5.0, 0.0, 1.0)
                    lat = lane + (target - lane) * (1.0 - np.cos(np.pi * tau)) / 2.0
                    v_tgt = LANE_SPEED[target]
                    s_up = np.where(
                        t < t_lc, s_up, (t_lc - t_arr) * v_lane + (t - t_lc) * (v_lane + (v_tgt - v_lane) * tau)
                    )
                    truth_lane = np.where(tau >= 0.5, target, lane)
                else:
                    truth_lane = np.full(t.shape, lane)
                # a few lateral excursions without lane change (0.8 m towards the left, 4 s)
                if rng.random() < 0.1:
                    t_ex = t_arr + rng.uniform(5.0, 0.8 * road_length_m / v_lane)
                    tau = np.clip((t - t_ex) / 4.0, 0.0, 1.0)
                    lat = lat + 0.8 / LANE_WIDTH * np.sin(np.pi * tau) ** 2
                inside = (s_up >= 0.0) & (s_up <= road_length_m)
                if inside.sum() < 5:
                    continue
                s = s_up if direction > 0 else road_length_m - s_up
                x, y, nx, ny = _centre(s, radius_m)
                off = np.array([_lane_offset(la, direction) for la in lat])
                if vclass == "Heavy Vehicle":
                    off = off + np.where(s < hand_over, hgv_offsets_m[0], hgv_offsets_m[1])
                px = x + off * nx + rng.normal(0.0, noise_std_m, t.shape)
                py = y + off * ny + rng.normal(0.0, noise_std_m, t.shape)
                vel = np.gradient(s_up, dt) * 3.6
                ids = np.full(t.shape, next_id)
                keep = inside.copy()
                if rng.random() < fragment_share:
                    s_hand = np.abs(s - hand_over) < 0.5 * v_lane  # about 1 s around the hand-over
                    keep &= ~s_hand
                    after = (s_up > (hand_over if direction > 0 else road_length_m - hand_over)) & inside
                    ids = np.where(after, next_id + 1, next_id)
                    next_id += 1
                next_id += 1
                rows.append(pd.DataFrame({"id": ids[keep], "time_sec": t[keep], "class": vclass, "utm_x": px[keep],
                                          "utm_y": py[keep], "vel": vel[keep],
                                          "orientation": float(direction)}))  # fmt: skip
                truth.append(pd.DataFrame({"id": ids[keep], "time_sec": t[keep], "lane": truth_lane[keep],
                                           "s": s[keep]}))  # fmt: skip
    df = pd.concat(rows, ignore_index=True)
    df = df.groupby("id").filter(lambda g: len(g) >= 5).sort_values(["id", "time_sec"]).reset_index(drop=True)
    df["datum"] = T0 + pd.to_timedelta(df["time_sec"], unit="s")
    df["length"] = df["class"].map(CLASS_LENGTH)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["utm_x"], df["utm_y"]), crs="EPSG:25832")
    tr = pd.concat(truth, ignore_index=True)
    tr = tr[tr["id"].isin(set(df["id"]))].assign(datum=lambda d: T0 + pd.to_timedelta(d["time_sec"], unit="s"))
    gdf.attrs["hand_over_s"] = float(hand_over)
    return gdf, tr[["id", "datum", "lane", "s"]].reset_index(drop=True)


# Helpers that are not in every distribution of the package (the private hook trajlab.io.readers.extra), loaded
# by name: the published package has no such module, and a static import would fail its type check.
try:
    _extra = importlib.import_module("trajlab.io.readers.extra")
except ImportError:  # pragma: no cover - the published package
    pass
else:
    globals().update(_extra.EXAMPLES)
    __all__ += sorted(_extra.EXAMPLES)
