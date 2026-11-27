# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Synthetic straight-road scenarios with known ground truth.

The generator builds a straight, eastbound motorway section in EPSG:25832
at an arbitrary round origin, not a real site (``ORIGIN``), with main lanes 1, 2, ... and an
optional auxiliary lane 0 on the right.
Vehicles move at constant speed in their lane; selected vehicles perform a
lane change with a cosine lateral profile (a long duration gives a slow
drift) and/or lateral *excursions* (out towards a lane boundary and back,
also used for aborted lane changes). Because every position is known in
closed form, the scenario comes with a ground-truth table for lanes,
lane-change crossovers and surrounding vehicles.

The true lane is the lane the driver *intends* to be in: it switches only
when a completed lane change crosses the boundary. Excursions and aborted
lane changes keep the lane, even if the vehicle centre briefly passes the
boundary.

Used by the tests and by the synthetic evaluation. Main functions: ``make_scenario``, ``default_scenario`` and
``merge_scenario``.

Coordinate conventions (the *intended* conventions of the pipeline):

* ``pos_lat > 0`` is left of the direction of travel. The road runs along
  +x, so the UTM northing offset ``y`` equals the true lateral position.
* Lane ``0`` is the auxiliary lane, lane ``1`` the rightmost main lane, and
  lane IDs increase to the left.
* ``*_left`` neighbours are in lane ID + 1, ``*_right`` neighbours in
  lane ID - 1.

Units: positions [m], times [s] after ``T0``, speeds [m/s].
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

#: UTM origin (easting, northing) [m] of the road start (x = 0) and of the right edge of the carriageway (y = 0); an
#: arbitrary round origin, not a real site.
ORIGIN = (500000.0, 5000000.0)
#: Timestamp of t = 0.
T0 = pd.Timestamp("2024-01-01 08:00:00")
#: Lane width [m].
LANE_WIDTH = 3.75
#: Extension [m] of the reference line beyond both road ends.
REF_LINE_MARGIN_M = 50.0


@dataclass
class LaneChange:
    """A lane change with a cosine lateral profile.

    Attributes:
        target_lane: True lane ID after the manoeuvre.
        t_start: Start of the lateral movement in seconds after ``T0``.
        duration: Duration of the lateral movement in seconds. The true crossover (lane boundary passed) is at
            ``t_start + duration / 2``. Defaults to 4.0.
    """

    target_lane: int
    t_start: float
    duration: float = 4.0

    @property
    def t_cross(self) -> float:
        """Time in seconds after ``T0`` at which the lane boundary is crossed."""
        return self.t_start + self.duration / 2.0


@dataclass
class Excursion:
    """A lateral excursion without lane change: out by ``amplitude`` and back.

    The lateral offset is ``amplitude * sin(pi * tau)^2`` for ``tau`` from 0
    to 1 over ``duration`` seconds, i.e. it peaks at ``t_start + duration /
    2``. A positive amplitude moves to the left. An aborted lane change is an
    excursion towards the target lane that turns back before (or shortly
    after) the boundary.

    Attributes:
        amplitude: Peak lateral offset in metres (positive = left).
        t_start: Start in seconds after ``T0``.
        duration: Duration in seconds. Defaults to 4.0.
    """

    amplitude: float
    t_start: float
    duration: float = 4.0

    def offset(self, t: np.ndarray) -> np.ndarray:
        """Return the lateral offset of the excursion, a ``sin²`` bump over ``duration``.

        Args:
            t: Times after ``T0`` [s].

        Returns:
            The lateral offset [m] at each time (0 outside the excursion).
        """
        tau = np.clip((np.asarray(t, dtype=float) - self.t_start) / self.duration, 0.0, 1.0)
        return self.amplitude * np.sin(np.pi * tau) ** 2


@dataclass
class Vehicle:
    """A vehicle moving at constant longitudinal speed.

    Attributes:
        id: Vehicle ID.
        lane: True lane ID at ``t = 0`` (before any lane change).
        x0: Longitudinal position along the road at ``t = 0`` in metres. May be negative (the vehicle enters the road
            later).
        speed: Constant longitudinal speed in m/s.
        length: Vehicle length in metres. Defaults to 4.5.
        vclass: Vehicle class label. Defaults to ``"Car"``.
        lane_change: Optional lane change. Defaults to None.
        x_range: Optional ``(x_min, x_max)`` window [m] outside of which the vehicle is not observed (used for
            auxiliary-lane traffic). Defaults to None (the whole road).
        excursions: Lateral excursions (no lane change). Defaults to none.
    """

    id: int
    lane: int
    x0: float
    speed: float
    length: float = 4.5
    vclass: str = "Car"
    lane_change: LaneChange | None = None
    x_range: tuple[float, float] | None = None
    excursions: list[Excursion] = field(default_factory=list)

    def x(self, t: np.ndarray) -> np.ndarray:
        """Return the longitudinal position at constant speed.

        Args:
            t: Times after ``T0`` [s].

        Returns:
            The position along the road [m] at each time.
        """
        return self.x0 + self.speed * t

    def y(self, t: np.ndarray) -> np.ndarray:
        """Return the true lateral position: the lane centre, the lane change (cosine profile) and the excursions.

        Args:
            t: Times after ``T0`` [s].

        Returns:
            The lateral position [m] at each time.
        """
        y_from = lane_center(self.lane)
        y = np.full(np.shape(t), y_from, dtype=float)
        lc = self.lane_change
        if lc is not None:
            y_to = lane_center(lc.target_lane)
            tau = np.clip((np.asarray(t) - lc.t_start) / lc.duration, 0.0, 1.0)
            y = y_from + (y_to - y_from) * (1.0 - np.cos(np.pi * tau)) / 2.0
        for exc in self.excursions:
            y = y + exc.offset(t)
        return y

    def true_lane(self, t: np.ndarray) -> np.ndarray:
        """Return the true lane ID; it switches to the target lane at the crossover of a lane change.

        Args:
            t: Times after ``T0`` [s].

        Returns:
            The lane ID at each time.
        """
        lanes = np.full(np.shape(t), self.lane, dtype=int)
        if self.lane_change is not None:
            lanes[np.asarray(t) >= self.lane_change.t_cross] = self.lane_change.target_lane
        return lanes


@dataclass
class Scenario:
    """A generated scenario.

    Attributes:
        gdf: Raw trajectories with columns ``id, datum, geometry, length, class, orientation`` in EPSG:25832.
        ref_line: Reference line along the direction of travel.
        truth: Ground truth, see :func:`make_scenario`.
        vehicles: The vehicle specifications used. Defaults to an empty list.
    """

    gdf: gpd.GeoDataFrame
    ref_line: LineString
    truth: dict[str, pd.DataFrame]
    vehicles: list[Vehicle] = field(default_factory=list)


def lane_center(lane: int, lane_width: float = LANE_WIDTH) -> float:
    """Return the true lateral centre of a lane.

    Args:
        lane: Lane ID (``0`` = auxiliary lane, ``1`` = rightmost main lane).
        lane_width: Lane width [m].

    Returns:
        Lateral position [m]; the right edge of the main carriageway is at ``0`` (the auxiliary lane lies at
        negative positions).
    """
    return (lane - 0.5) * lane_width


def frame_times(duration_s: float, fps: float = 30.0) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Build the common camera clock.

    Args:
        duration_s: Recording duration [s].
        fps: Frame rate [Hz].

    Returns:
        Tuple ``(t, datum)``: times [s after ``T0``] as a float array (``round(duration_s * fps) + 1`` frames) and
        the corresponding timestamps rounded to whole nanoseconds.
    """
    n = int(round(duration_s * fps)) + 1
    t = np.arange(n) / fps
    datum = T0 + pd.to_timedelta(np.round(np.arange(n) * 1e9 / fps).astype(np.int64), unit="ns")
    return t, pd.DatetimeIndex(datum)


def make_scenario(
    vehicles: Sequence[Vehicle],
    road_length: float = 600.0,
    duration_s: float = 30.0,
    fps: float = 30.0,
    noise_std: float = 0.0,
    seed: int = 0,
    truth_times: np.ndarray | None = None,
    include_length: bool = True,
) -> Scenario:
    """Sample the given vehicles on a straight road.

    Vehicles observed in fewer than two frames are left out.

    Args:
        vehicles: The vehicles (:class:`Vehicle`).
        road_length: Observed road length [m] (``x`` in ``[0, road_length]``). The reference line extends
            ``REF_LINE_MARGIN_M`` beyond both ends, so no point is clamped by the pipeline's projection step.
        duration_s: Recording duration [s].
        fps: Sampling rate [Hz].
        noise_std: Standard deviation of Gaussian noise added to both UTM coordinates [m].
        seed: Seed for the noise generator.
        truth_times: Times [s after ``T0``] at which to compute the true neighbours. Defaults to every 2 s.
        include_length: Whether to emit the ``length`` column.

    Returns:
        A :class:`Scenario`. ``truth`` holds three DataFrames:

        * ``lanes``: ``id, datum, t, lane, x, y`` for every sample, where ``x``/``y`` are the noise-free road
            coordinates [m].
        * ``crossovers``: ``id, from_lane, to_lane, direction, t_cross, datum_cross`` for every lane change
            (``direction`` is ``"left"`` for a move towards a higher lane ID).
        * ``neighbours``: ``id, datum, t, lane, x`` plus ``id_<pos>`` for the six surrounding positions at each of
            ``truth_times``.
    """
    rng = np.random.default_rng(seed)
    t, datum = frame_times(duration_s, fps)

    frames = []
    for veh in vehicles:
        x = veh.x(t)
        x_min, x_max = veh.x_range if veh.x_range is not None else (0.0, road_length)
        mask = (x >= max(0.0, x_min)) & (x <= min(road_length, x_max))
        if mask.sum() < 2:
            continue
        tv = t[mask]
        frames.append(
            pd.DataFrame(
                {
                    "id": veh.id,
                    "datum": datum[mask],
                    "t": tv,
                    "x": x[mask],
                    "y": veh.y(tv),
                    "lane": veh.true_lane(tv),
                    "length": veh.length,
                    "class": veh.vclass,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)

    utm_x = ORIGIN[0] + df["x"].to_numpy()
    utm_y = ORIGIN[1] + df["y"].to_numpy()
    if noise_std > 0:
        utm_x = utm_x + rng.normal(0.0, noise_std, len(df))
        utm_y = utm_y + rng.normal(0.0, noise_std, len(df))

    cols = ["id", "datum", "length", "class"] if include_length else ["id", "datum", "class"]
    gdf = gpd.GeoDataFrame(
        df[cols].assign(orientation=1.0),
        geometry=gpd.points_from_xy(utm_x, utm_y),
        crs="EPSG:25832",
    )
    ref_line = LineString(
        [
            (ORIGIN[0] - REF_LINE_MARGIN_M, ORIGIN[1]),
            (ORIGIN[0] + road_length + REF_LINE_MARGIN_M, ORIGIN[1]),
        ]
    )

    crossovers = pd.DataFrame(
        [
            {
                "id": v.id,
                "from_lane": v.lane,
                "to_lane": v.lane_change.target_lane,
                "direction": "left" if v.lane_change.target_lane > v.lane else "right",
                "t_cross": v.lane_change.t_cross,
                "datum_cross": T0 + pd.Timedelta(seconds=v.lane_change.t_cross),
            }
            for v in vehicles
            if v.lane_change is not None and v.id in set(df["id"])
        ]
    )

    if truth_times is None:
        truth_times = np.arange(0.0, duration_s + 1e-9, 2.0)
    neighbours = _true_neighbours(df, truth_times, fps)

    truth = {
        "lanes": df[["id", "datum", "t", "lane", "x", "y"]],
        "crossovers": crossovers,
        "neighbours": neighbours,
    }
    return Scenario(gdf=gdf, ref_line=ref_line, truth=truth, vehicles=list(vehicles))


def _true_neighbours(df: pd.DataFrame, truth_times: np.ndarray, fps: float) -> pd.DataFrame:
    """Compute the true surrounding vehicles at the given times.

    Args:
        df: Per-sample truth with ``id, datum, t, lane, x``.
        truth_times: Times [s]; each is snapped to the nearest frame.
        fps: Sampling rate [Hz].

    Returns:
        One row per vehicle present at each truth time with ``id, datum, t, lane, x`` and the IDs of the nearest
        vehicle ahead and behind in the same lane (``id_front``, ``id_rear``), in lane + 1 (``*_left``) and in
        lane - 1 (``*_right``). Missing neighbours are NaN.
    """
    rows = []
    frame_idx = np.round(df["t"].to_numpy() * fps).astype(int)
    for t_sel in truth_times:
        snap = frame_idx == int(round(t_sel * fps))
        snap_df = df.loc[snap]
        for _, ego in snap_df.iterrows():
            rec = {"id": ego["id"], "datum": ego["datum"], "t": ego["t"], "lane": ego["lane"], "x": ego["x"]}
            for suffix, offset in (("", 0), ("_left", 1), ("_right", -1)):
                same = snap_df[(snap_df["lane"] == ego["lane"] + offset) & (snap_df["id"] != ego["id"])]
                ahead = same[same["x"] > ego["x"]]
                behind = same[same["x"] < ego["x"]]
                rec[f"id_front{suffix}"] = ahead.loc[ahead["x"].idxmin(), "id"] if len(ahead) else np.nan
                rec[f"id_rear{suffix}"] = behind.loc[behind["x"].idxmax(), "id"] if len(behind) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def _stream(
    first_id: int,
    lane: int,
    speed: float,
    spacing: float,
    anchor_x: float,
    road_length: float,
    duration_s: float,
    skip_anchor: bool = False,
    **kwargs: Any,  # further Vehicle fields (length, vclass, x_range, ...)
) -> list[Vehicle]:
    """Create a platoon of equally spaced vehicles in one lane.

    The stream contains a vehicle at ``anchor_x`` (at ``t = 0``) and every
    ``spacing`` metres before and after it, limited to vehicles that are
    on the road at some point during the recording.

    Args:
        first_id: ID of the first vehicle; IDs are consecutive.
        lane: True lane ID.
        speed: Speed [m/s].
        spacing: Centre-to-centre spacing [m].
        anchor_x: Position of one stream member at ``t = 0`` [m].
        road_length: Road length [m].
        duration_s: Recording duration [s].
        skip_anchor: Leave the anchor slot empty.
        **kwargs: Passed to :class:`Vehicle`.

    Returns:
        List of :class:`Vehicle`, ordered from front to back.
    """
    k_max = int(np.floor((road_length - anchor_x) / spacing))
    k_min = int(np.ceil((-anchor_x - speed * duration_s) / spacing))
    vehicles = []
    vid = first_id
    for k in range(k_max, k_min - 1, -1):
        if skip_anchor and k == 0:
            continue
        vehicles.append(Vehicle(id=vid, lane=lane, x0=anchor_x + k * spacing, speed=speed, **kwargs))
        vid += 1
    return vehicles


def default_scenario(
    aux_lane_x: tuple[float, float] | None = None,
    lane_changes: bool = True,
    noise_std: float = 0.0,
    seed: int = 0,
    road_length: float = 600.0,
    duration_s: float = 30.0,
    fps: float = 30.0,
    include_length: bool = True,
) -> Scenario:
    """Build the standard 3-lane test scenario.

    Lanes 1, 2 and 3 carry platoons at 25, 28 and 32 m/s with spacings of
    50, 120 and 140 m, so the rightmost lane is the busiest and every
    200 m GMM window holds thousands of points. The vehicle in front of and
    behind each lane changer in the source lane is half a spacing away, and
    the changer enters the middle of a gap in the target lane, so no two
    vehicles in the same lane ever come closer than about 20 m.

    With ``lane_changes=True`` the scenario contains:

    * vehicle ``1``: lane 1 -> lane 2 ("left"), crossover at ``t = 10 s``;
    * vehicle ``2``: lane 3 -> lane 2 ("right"), crossover at ``t = 18 s``.

    With ``aux_lane_x=(x_min, x_max)`` an auxiliary lane (lane 0) is
    observed between ``x_min`` and ``x_max``, carrying a 22 m/s platoon
    with 40 m spacing (IDs from 900).

    Args:
        aux_lane_x: Longitudinal range ``(x_min, x_max)`` of the auxiliary lane [m], or ``None``.
        lane_changes: Whether to include the two lane changers.
        noise_std: Gaussian position noise [m].
        seed: Noise seed.
        road_length: Road length [m].
        duration_s: Recording duration [s].
        fps: Sampling rate [Hz].
        include_length: Whether to emit the ``length`` column.

    Returns:
        A :class:`Scenario` (see :func:`make_scenario`).
    """
    speeds = {1: 25.0, 2: 28.0, 3: 32.0}
    spacings = {1: 50.0, 2: 120.0, 3: 140.0}
    vehicles = []
    anchors = {1: 10.0, 2: 0.0, 3: 30.0}

    if lane_changes:
        # Vehicle 1: lane 1 -> 2, crossing at t = 10 s at x = 260 m.
        lc1 = LaneChange(target_lane=2, t_start=8.0)
        x_cross1 = 260.0
        v1 = Vehicle(id=1, lane=1, x0=x_cross1 - speeds[1] * lc1.t_cross, speed=speeds[1], lane_change=lc1)
        # Target-lane gap centre at the crossover, source-lane slot around v1.
        anchors[2] = x_cross1 + spacings[2] / 2.0 - speeds[2] * lc1.t_cross
        anchors[1] = v1.x0 + spacings[1] / 2.0

        # Vehicle 2: lane 3 -> 2, crossing at t = 18 s in the lane-2 gap
        # closest to x = 330 m.
        lc2 = LaneChange(target_lane=2, t_start=16.0)
        lane2_at_cross = anchors[2] + speeds[2] * lc2.t_cross
        gap_centres = lane2_at_cross + spacings[2] / 2.0 + spacings[2] * np.arange(-10, 11)
        x_cross2 = gap_centres[np.argmin(np.abs(gap_centres - 330.0))]
        v2 = Vehicle(id=2, lane=3, x0=x_cross2 - speeds[3] * lc2.t_cross, speed=speeds[3], lane_change=lc2)
        anchors[3] = v2.x0 + spacings[3] / 2.0
        vehicles += [v1, v2]

    next_id = 100
    for lane in (1, 2, 3):
        stream = _stream(next_id, lane, speeds[lane], spacings[lane], anchors[lane], road_length, duration_s)
        vehicles += stream
        next_id += 100

    if aux_lane_x is not None:
        vehicles += _stream(900, 0, 22.0, 40.0, aux_lane_x[0] + 20.0, road_length, duration_s, x_range=aux_lane_x)

    return make_scenario(
        vehicles,
        road_length=road_length,
        duration_s=duration_s,
        fps=fps,
        noise_std=noise_std,
        seed=seed,
        include_length=include_length,
    )


def merge_scenario(
    aux_lane_x: tuple[float, float] = (150.0, 450.0),
    x_cross: float = 350.0,
    road_length: float = 600.0,
    duration_s: float = 30.0,
    fps: float = 30.0,
) -> Scenario:
    """Build a 3-lane road with one vehicle merging from the auxiliary lane.

    Lanes 1-3 carry the platoons of :func:`default_scenario` (without its
    lane changers). Vehicle ``3`` drives at the lane-1 speed (25 m/s) in the
    middle of a lane-1 gap; it is observed from ``aux_lane_x[0]`` on (first on the
    auxiliary lane) and merges into lane 1 ("left", lane 0 -> 1) with
    its crossover at ``x_cross`` (inside the auxiliary section) at ``t = 12 s``. It is
    therefore never closer than half a lane-1 spacing (25 m) to any vehicle
    in the same lane. The true neighbours are computed every 0.5 s.

    Args:
        aux_lane_x: Longitudinal range of the auxiliary lane in road metres; only its start is used (the merging
            vehicle is observed from there to the road end).
        x_cross: Road position of the merge crossover [m].
        road_length: Road length [m].
        duration_s: Recording duration [s].
        fps: Sampling rate [Hz].

    Returns:
        A :class:`Scenario`; vehicle ``3`` is the merging vehicle.
    """
    speeds = {1: 25.0, 2: 28.0, 3: 32.0}
    spacings = {1: 50.0, 2: 120.0, 3: 140.0}
    t_cross = 12.0
    lc = LaneChange(target_lane=1, t_start=t_cross - 2.0)
    merger = Vehicle(
        id=3,
        lane=0,
        x0=x_cross - speeds[1] * t_cross,
        speed=speeds[1],
        lane_change=lc,
        x_range=(aux_lane_x[0], road_length),
    )
    anchors = {1: merger.x0 + spacings[1] / 2.0, 2: 0.0, 3: 30.0}
    vehicles = [merger]
    next_id = 100
    for lane in (1, 2, 3):
        vehicles += _stream(next_id, lane, speeds[lane], spacings[lane], anchors[lane], road_length, duration_s)
        next_id += 100
    return make_scenario(
        vehicles,
        road_length=road_length,
        duration_s=duration_s,
        fps=fps,
        truth_times=np.arange(0.0, duration_s + 1e-9, 0.5),
    )


def min_same_lane_gap(truth_lanes: pd.DataFrame) -> float:
    """Return the smallest centre-to-centre gap between two vehicles in the same true lane at the same instant.

    A sanity check for scenario design.

    Args:
        truth_lanes: ``truth["lanes"]`` of a scenario.

    Returns:
        Minimum gap [m] (``inf`` if no lane is ever shared).
    """
    df = truth_lanes.sort_values(["datum", "lane", "x"])
    gaps = df.groupby(["datum", "lane"])["x"].diff().dropna()
    return float(gaps.min()) if len(gaps) else float("inf")
