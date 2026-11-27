# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Detect lane changes from the smoothed lateral speed (page 07 of the pipeline steps 01-10).

As in Hofinger & Fellendorf (2023), the interval in which the smoothed lateral speed (``lateral_speed``) exceeds a
threshold marks the start and the end of a lane change; the interval is kept if its lateral displacement is large
enough. ``detect_lane_changes`` runs the detection per vehicle and returns the event table.

Conventions: ``pos_lon`` [m] runs along the travel direction, ``pos_lat`` [m] is positive to the left; lane 0 is the
auxiliary or ramp lane, 1 the rightmost main lane, -1 not assigned. ``lc_direction`` is +1 for a change to the left
(larger ``pos_lat``, higher lane ID) and -1 for a change to the right.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.processing.lane_changes.lateral_speed import SEWMA_WIDTH_DEFAULT_SEC, smooth_lateral_speed
from trajlab.typing import EventFrame, FloatArray, TrackFrame


@dataclass(frozen=True)
class LaneChangeParams:
    """Settings of the lane-change detector (``detect_lane_changes``), as the lane assignment takes them.

    Attributes:
        lat_speed_threshold_mps: Threshold [m/s] on the smoothed lateral speed. Defaults to 0.1.
        min_displacement_m: Minimum lateral displacement [m] of an interval. Defaults to 1.5.
        median_kernel_sec: Width of the median filter [s]. Defaults to 0.167.
        sewma_halfwidth_sec: Half-width of the SEWMA kernel [s]. Defaults to 0.5.
        sewma_width_sec: Kernel width ``T`` of the SEWMA [s]. Defaults to ``SEWMA_WIDTH_DEFAULT_SEC`` (0.316 s).
    """

    lat_speed_threshold_mps: float = 0.1
    min_displacement_m: float = 1.5
    median_kernel_sec: float = 0.167
    sewma_halfwidth_sec: float = 0.5
    sewma_width_sec: float = SEWMA_WIDTH_DEFAULT_SEC


def _find_maneuver_boundaries_worker(
    args: tuple[TrackFrame, float, float | None, float, float, float, float, float],
) -> list[dict[str, Any]]:  # Any: event values are ids, times, lanes and floats
    """Detect the lane changes of one vehicle (worker of ``detect_lane_changes``).

    Args:
        args: ``(df_veh, lat_speed_threshold_mps, alpha, frame_rate, min_displacement_m, median_kernel_sec,
            sewma_halfwidth_sec, sewma_width_sec)``: the samples of one vehicle sorted by time and the detector
            settings (see ``detect_lane_changes``).

    Returns:
        One dict per detected lane change with the columns of ``detect_lane_changes``, in the order of the
        start samples; empty for fewer than 5 samples or a non-positive median sampling interval.
    """
    (
        df_veh,
        lat_speed_threshold_mps,
        alpha,
        frame_rate,
        min_displacement_m,
        median_kernel_sec,
        sewma_halfwidth_sec,
        sewma_width_sec,
    ) = args

    if len(df_veh) < 5:
        return []

    t_seconds = (df_veh[C.TIME] - df_veh[C.TIME].min()).dt.total_seconds().to_numpy()
    dt_s = float(np.median(np.diff(t_seconds))) if len(t_seconds) > 1 else 0.0
    if not dt_s > 0:
        return []
    datums = df_veh[C.TIME].values
    pos_lon = df_veh[C.POS_LON].values
    lane = df_veh[C.LANE].values
    speed = df_veh[C.SPEED].values
    class_veh = str(df_veh[C.CLASS].iloc[0]) if C.CLASS in df_veh.columns else "unknown"

    # Detection runs on the absolute lateral position (a lane-centre offset
    # snaps back at every lane change and cannot carry one). Lateral
    # velocity in m/s; the filter widths are given in seconds and converted
    # with this vehicle's own sampling interval.
    pos_lat: FloatArray = df_veh[C.POS_LAT].values  # type: ignore[assignment]  # pandas-stubs: .values may be an ExtensionArray
    sewma_filtered = smooth_lateral_speed(
        t_seconds, pos_lat, median_kernel_sec, sewma_halfwidth_sec, sewma_width_sec, alpha=alpha
    )

    def _intervals(mask: npt.NDArray[np.bool_]) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        """Return the first and the last index of each run of True in ``mask``."""
        padded = np.concatenate(([False], mask, [False]))
        changes = np.diff(padded.astype(np.int8))
        return np.where(changes == 1)[0], np.where(changes == -1)[0] - 1

    detected_intervals = []

    # Increasing pos_lat is a move to the left, i.e. to a higher lane ID
    # (lc_direction = +1); decreasing pos_lat is a move to the right.
    starts, ends = _intervals(sewma_filtered > lat_speed_threshold_mps)
    for s, e in zip(starts, ends):
        if pos_lat[e] - pos_lat[s] > min_displacement_m:
            idx = np.argmax(sewma_filtered[s : e + 1]) + s
            detected_intervals.append((s, idx, e, C.LC_LEFT))

    starts, ends = _intervals(sewma_filtered < -lat_speed_threshold_mps)
    for s, e in zip(starts, ends):
        if pos_lat[e] - pos_lat[s] < -min_displacement_m:
            idx = np.argmin(sewma_filtered[s : e + 1]) + s
            detected_intervals.append((s, idx, e, C.LC_RIGHT))

    detected_intervals.sort(key=lambda x: x[0])
    maneuvers = []

    def _value(col: str, row: int) -> Any:  # Any: the column's scalar (id or float)
        """Return ``df_veh[col]`` at position ``row``, NaN if the column is missing."""
        return df_veh[col].values[row] if col in df_veh.columns else np.nan

    for start_idx, idx, end_idx, direction in detected_intervals:
        side = "left" if direction == C.LC_LEFT else "right"

        maneuver = {
            C.ID: df_veh[C.ID].iloc[0],
            C.CLASS: class_veh,
            "lc_direction": direction,
            "direction": df_veh[C.ORIENTATION].iloc[0] if C.ORIENTATION in df_veh.columns else np.nan,
            "frame_lc": t_seconds[idx] * frame_rate,
            "time_start": datums[start_idx],
            "time_lc": datums[idx],
            "time_end": datums[end_idx],
            "duration_sec": pd.Timedelta(datums[end_idx] - datums[start_idx]).total_seconds(),
            "lane_start": lane[start_idx],
            "lane_end": lane[end_idx],
            "speed_start": speed[start_idx],
            "speed_lc": speed[idx],
            "speed_end": speed[end_idx],
            "pos_lon_lc": pos_lon[idx],
            "id_front_start": _value(f"id_front_{side}", start_idx),
            "id_rear_start": _value(f"id_rear_{side}", start_idx),
            "id_front_end": _value(C.ID_FRONT, end_idx),
            "id_rear_end": _value(C.ID_REAR, end_idx),
            "rel_speed_rear_start": _value(f"rel_speed_rear_{side}", start_idx),
            "rel_speed_front_start": _value(f"rel_speed_front_{side}", start_idx),
            "rel_speed_rear_end": _value(C.REL_SPEED_REAR, end_idx),
            "rel_speed_front_end": _value(C.REL_SPEED_FRONT, end_idx),
            "clearance_rear_start": _value(f"clearance_rear_{side}", start_idx),
            "clearance_front_start": _value(f"clearance_front_{side}", start_idx),
            "clearance_front_end": _value(C.CLEARANCE_FRONT, end_idx),
            "clearance_rear_end": _value(C.CLEARANCE_REAR, end_idx),
            "headway_front_start": _value(f"headway_front_{side}", start_idx),
            "headway_rear_start": _value(f"headway_rear_{side}", start_idx),
            "headway_rear_end": _value(C.HEADWAY_REAR, end_idx),
            "headway_front_end": _value(C.HEADWAY_FRONT, end_idx),
        }
        maneuvers.append(maneuver)

    return maneuvers


def detect_lane_changes(
    df_points: TrackFrame,
    lat_speed_threshold_mps: float = 0.1,
    alpha: float | None = None,
    n_cores: int | None = None,
    frame_rate: float = 30.0,
    min_displacement_m: float = 1.5,
    median_kernel_sec: float = 0.167,
    sewma_halfwidth_sec: float = 0.5,
    sewma_width_sec: float = SEWMA_WIDTH_DEFAULT_SEC,
) -> EventFrame:
    """Detect all lane changes and return their start, crossing and end with kinematics and neighbors.

    Entry function of page 07 of the pipeline steps 01-10 (``docs/pipeline/07_lane_change_detection.md``). Requires
    the columns ``id``, ``datum``, ``pos_lon`` [m], ``pos_lat`` [m], ``lane`` and ``speed``; returns an event table
    and leaves the tracks unchanged. Inside the pipeline ``assign_lanes`` (pages 08 and 09) calls it at the native
    frame rate; ``run_pipeline_detailed(...).events`` is that table, classified and enriched with neighbor
    attributes. Calling this function on the resampled (10 Hz) output detects the events again on fewer samples and
    can give slightly different times; use it for standalone data. Method: Thiemann, Treiber & Kesting (2008),
    Hofinger & Fellendorf (2023).

    Example:
        >>> import trajlab
        >>> from trajlab.processing.lane_changes import detect_lane_changes
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = trajlab.run_pipeline(raw[raw["orientation"] > 0], ref_east)
        >>> events = detect_lane_changes(tracks, lat_speed_threshold_mps=0.1)

    For each vehicle, the lateral speed ``d pos_lat / dt`` [m/s] is median-filtered and smoothed with the symmetric
    exponential kernel of Thiemann, Treiber & Kesting (2008) (SEWMA, width ``sewma_width_sec``). As in Hofinger &
    Fellendorf (2023), a threshold on the smoothed lateral speed marks the start and the end of a lane change:
    intervals in which the smoothed lateral speed exceeds ``lat_speed_threshold_mps`` and whose lateral
    displacement exceeds ``min_displacement_m`` are accepted. Filter widths are given in seconds and converted to
    samples with each vehicle's median sampling interval, so the result does not depend on the frame rate.

    The defaults reproduce the former behaviour at 30 Hz (threshold 0.003 per pseudo-frame of 1/33.3 s, median
    kernel 5 samples, SEWMA half-width 15 samples).

    Args:
        df_points: Trajectory samples in the pipeline schema. Needs at least ``id``, ``datum`` (time), ``pos_lon``,
            ``pos_lat``, ``lane`` and ``speed``; ``class``, ``orientation`` and the neighbour columns
            (``id_front_left``, ``clearance_front``, ...) are read if present (missing neighbour columns are NaN).
        lat_speed_threshold_mps: Threshold [m/s] on the smoothed lateral speed that marks a lane-change interval.
        alpha: Deprecated per-sample SEWMA decay factor. If given, it is used as is for every vehicle (dependent on
            the sampling rate) and a ``DeprecationWarning`` is emitted; None uses ``sewma_width_sec``.
        n_cores: Number of worker processes for the per-vehicle detection; None or <= 1 runs sequentially, which is
            faster here (see the note at the dispatch). Parallelise around whole recordings instead.
        frame_rate: Recording frame rate [Hz], used only to express the crossing time as a frame number
            (``frame_lc``).
        min_displacement_m: Minimum lateral displacement [m] over the interval for it to count as a lane change.
        median_kernel_sec: Width of the median filter [s], rounded to an odd number of samples.
        sewma_halfwidth_sec: Half-width of the SEWMA kernel [s].
        sewma_width_sec: Kernel width ``T`` of the SEWMA [s]; per vehicle ``alpha = exp(-dt / T)`` with its median
            sampling interval ``dt``. The default (0.3164 s) is the former ``alpha = 0.9`` at 30 Hz.

    Returns:
        One row per detected lane change (an empty DataFrame without columns if there is none) with the columns
        ``id``, ``class``, ``lc_direction`` (+1 left, i.e. towards larger ``pos_lat`` and a higher lane ID; -1
        right), ``direction`` (the vehicle's ``orientation``), ``frame_lc`` (crossing time in frames since the
        vehicle's first sample), ``time_start``, ``time_lc``, ``time_end`` [datetime] (start, peak of the smoothed
        lateral speed, end), ``duration_sec`` [s], ``lane_start``, ``lane_end``, ``speed_start``, ``speed_lc``,
        ``speed_end`` (unit of the ``speed`` column, km/h in the pipeline), ``pos_lon_lc`` [m] and the neighbour
        attributes ``id_*``, ``rel_speed_*`` (unit of ``speed``), ``clearance_*`` [m] and ``headway_*`` [m]
        (centre distance) of front and rear at the start (``*_start``, on the target side) and at the end
        (``*_end``, in the own lane).
    """
    require_columns(df_points, (C.ID, C.TIME, C.POS_LON, C.POS_LAT, C.LANE, C.SPEED), "detect_lane_changes")
    df_points = df_points.sort_values(by=[C.ID, C.TIME]).copy()

    required_cols = [
        C.REL_SPEED_REAR_LEFT,
        C.REL_SPEED_FRONT_LEFT,
        C.REL_SPEED_REAR,
        C.REL_SPEED_FRONT,
        C.CLEARANCE_REAR_LEFT,
        C.CLEARANCE_FRONT_LEFT,
        C.CLEARANCE_FRONT,
        C.CLEARANCE_REAR,
        C.HEADWAY_FRONT_LEFT,
        C.HEADWAY_REAR_LEFT,
        C.HEADWAY_REAR,
        C.HEADWAY_FRONT,
        C.ID_FRONT_LEFT,
        C.ID_REAR_LEFT,
        C.ID_FRONT,
        C.ID_REAR,
        C.REL_SPEED_REAR_RIGHT,
        C.REL_SPEED_FRONT_RIGHT,
        C.CLEARANCE_REAR_RIGHT,
        C.CLEARANCE_FRONT_RIGHT,
        C.HEADWAY_FRONT_RIGHT,
        C.HEADWAY_REAR_RIGHT,
        C.ID_FRONT_RIGHT,
        C.ID_REAR_RIGHT,
    ]
    for col in required_cols:
        if col not in df_points.columns:
            df_points[col] = np.nan

    lc_vehicle_ids = df_points[C.ID].unique()
    if len(lc_vehicle_ids) == 0:
        return pd.DataFrame()

    groups = [group for _, group in df_points.groupby(C.ID)]

    if alpha is not None:
        warnings.warn(
            "detect_lane_changes(alpha=...) is a per-sample decay factor and depends on the sampling rate; "
            "use sewma_width_sec (seconds) instead",
            DeprecationWarning,
            stacklevel=2,
        )
    worker_args = [
        (
            grp,
            lat_speed_threshold_mps,
            alpha,
            frame_rate,
            min_displacement_m,
            median_kernel_sec,
            sewma_halfwidth_sec,
            sewma_width_sec,
        )
        for grp in groups
    ]

    # A vehicle is a millisecond of work. Handing one to another process costs
    # a fresh interpreter that has to import numpy, pandas and scipy, plus the
    # pickling of its trajectory across the process boundary - on a spawn
    # platform that is well over a second before any work is done. Measured on
    # exiD recording 53 (996 vehicles, 149 118 points), the pool loses at every
    # width: 0.90 s sequential against 6.22 s on four workers, 8.77 s on
    # sixteen and 13.47 s on thirty-two. Each additional process makes it
    # worse, which is the signature of a fixed per-worker cost that the work
    # cannot amortise.
    #
    # So the pool is off unless a caller asks for it, and the default is
    # sequential. Parallelism for this pipeline belongs one level up, around
    # whole recordings or files, where a worker is handed minutes of work and
    # the same start-up cost disappears into it - measured there at 3.3x on
    # eight workers over eight recordings.
    all_maneuvers = []

    if n_cores is None or n_cores <= 1:
        results = [_find_maneuver_boundaries_worker(arg) for arg in worker_args]
    else:
        try:
            with ProcessPoolExecutor(max_workers=n_cores) as executor:
                results = list(executor.map(_find_maneuver_boundaries_worker, worker_args))
        except Exception:
            # Kept broad on purpose: the pool fails in platform-dependent ways (BrokenProcessPool when a worker
            # dies or a spawned interpreter cannot import __main__, pickling errors, OSError / RuntimeError at
            # start-up), and exceptions raised inside a worker arrive here as well. The sequential rerun gives the
            # result, or raises a worker's own exception again with a usable traceback.
            results = [_find_maneuver_boundaries_worker(arg) for arg in worker_args]

    for res in results:
        all_maneuvers.extend(res)

    if not all_maneuvers:
        return pd.DataFrame()

    return pd.DataFrame(all_maneuvers)


__all__ = ["LaneChangeParams", "detect_lane_changes"]
