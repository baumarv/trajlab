# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reconstruct speed and acceleration per vehicle (page 05 of the pipeline steps 01-10).

``reconstruct_kinematics`` is the entry function of the step: Savitzky-Golay smoothing of both coordinates, or the
Montanino & Punzo reconstruction (``montanino_punzo``, or a filter of ``filters``) of ``pos_lon`` with
Savitzky-Golay for ``pos_lat``; optionally a spatial correction before (``spatial_correction``) and the cut of the
track ends after (``track_ends``).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.processing.kinematics import montanino_punzo as kinematics_mp
from trajlab.processing.kinematics.savgol import apply_kinematic_smoothing
from trajlab.processing.kinematics.track_ends import trim_track_ends, trim_track_ends_fixed
from trajlab.processing.reference_line.projection import check_pos_lon_increasing
from trajlab.reconstruction_params import MontaninoPunzoConfig
from trajlab.typing import FloatArray, TrackFrame

#: Values of ``KinematicsParams.method``.
KINEMATICS_METHODS = ("savgol", "montanino_punzo")


@dataclass(frozen=True, eq=False)
class KinematicsParams:
    """Parameters of ``reconstruct_kinematics``; defaults of the preset ``drone_hgv_paper``.

    Attributes:
        method: ``"montanino_punzo"`` (Montanino & Punzo for ``pos_lon``) or ``"savgol"`` (Savitzky-Golay for both
            coordinates). Defaults to ``"montanino_punzo"``.
        smooth_window_sec: Savitzky-Golay window [s]. Defaults to 4.0.
        smooth_window_frames: Explicit window in frames; wins over ``smooth_window_sec`` when set. Defaults to None.
        poly_order: Savitzky-Golay polynomial order. Defaults to 2.
        max_reversal_m: Vehicles moving backwards by more than this [m] are dropped. Defaults to 15.0.
        lateral_smooth_window_sec: Savitzky-Golay window [s] of ``pos_lat`` with ``montanino_punzo``; None uses the
            longitudinal window. Defaults to None.
        direction_consistency_min: Minimum share (0-1) of vehicles whose ``pos_lon`` increases. Defaults to 0.9.
        mp: Parameters of the Montanino & Punzo reconstruction (``trim_track_ends_sec`` = 2.0 s as in the preset).
        reconstruction: Filter spec that replaces the Montanino & Punzo steps (``filters.track_kinematics``); None
            for Montanino & Punzo. Defaults to None.
        spatial_correction_profiles: Profiles of ``spatial_correction.estimate_spatial_bias`` to remove a spatially
            fixed position error first; None for no correction. Defaults to None.
    """

    method: str = "montanino_punzo"
    smooth_window_sec: float = 4.0
    smooth_window_frames: int | None = None
    poly_order: int = 2
    max_reversal_m: float = 15.0
    lateral_smooth_window_sec: float | None = None
    direction_consistency_min: float = 0.9
    mp: MontaninoPunzoConfig = field(default_factory=MontaninoPunzoConfig)
    reconstruction: Mapping[str, Any] | None = None  # Any: the values of a filter spec
    spatial_correction_profiles: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        """Check ``method``.

        Raises:
            ValueError: If ``method`` is not in ``KINEMATICS_METHODS``.
        """
        if self.method not in KINEMATICS_METHODS:
            raise ValueError(f"method must be one of {KINEMATICS_METHODS}, got {self.method!r}")


@dataclass(frozen=True, eq=False)
class KinematicsResult:
    """Result of ``reconstruct_kinematics``.

    Attributes:
        tracks: The samples with smoothed positions, ``speed`` [km/h] and ``acceleration`` [m/s^2].
        mp_tracks: Vehicle ID -> its Montanino & Punzo reconstruction (``TrackKinematics``, with the 10 Hz grid
            values); empty for ``savgol``.
        counters: Counters of the Montanino & Punzo reconstruction (vehicles, too short, the track-end report); empty
            for ``savgol``.
        spatial_corrected_share: Share of the rows on corrected lanes; None without a spatial correction.
    """

    tracks: TrackFrame
    mp_tracks: dict[Hashable, kinematics_mp.TrackKinematics]
    counters: dict[str, Any]  # Any: counts and the track-end report
    spatial_corrected_share: float | None = None


def reconstruct_kinematics(tracks: TrackFrame, *, params: KinematicsParams | None = None) -> KinematicsResult:
    """Smooth the positions and derive ``speed`` [km/h] and ``acceleration`` [m/s^2] per vehicle.

    Entry function of page 05 of the pipeline steps 01-10 (``docs/pipeline/05_kinematics.md``). Requires the columns
    ``id``, ``datum``, ``pos_lon`` and ``pos_lat`` [m] (``project_to_reference_line``); smooths ``pos_lon`` and
    ``pos_lat`` and adds ``speed`` [km/h], ``acceleration`` [m/s^2] and, with Montanino & Punzo,
    ``mp_reconstructed`` [bool]. Vehicles moving backwards by more than ``max_reversal_m`` are dropped. Method:
    Montanino & Punzo (2013, 2015) for ``pos_lon``, Savitzky-Golay (1964) for ``pos_lat`` (and for both with
    ``method="savgol"``).

    Example:
        >>> import trajlab
        >>> from trajlab.processing.kinematics import KinematicsParams, reconstruct_kinematics
        >>> from trajlab.processing.reference_line import project_to_reference_line
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = project_to_reference_line(raw[raw["orientation"] > 0], ref_east)
        >>> smoothed = reconstruct_kinematics(tracks, params=KinematicsParams(method="savgol")).tracks

    Args:
        tracks: Samples of one direction of travel (a DataFrame or a GeoDataFrame). Not modified.
        params: Parameters; None uses ``KinematicsParams()``.

    Returns:
        The tracks, the per-vehicle Montanino & Punzo results and the counters.
    """
    params = params or KinematicsParams()
    require_columns(tracks, (C.ID, C.TIME, C.POS_LON, C.POS_LAT), "reconstruct_kinematics")
    check_pos_lon_increasing(tracks, "reconstruct_kinematics", params.direction_consistency_min)
    df = tracks
    if params.reconstruction:
        from trajlab.processing.kinematics.filters import validate_reconstruction_spec

        validate_reconstruction_spec(params.reconstruction)
    # 1. optional spatial correction of a fixed position error
    corrected_share = None
    if params.spatial_correction_profiles is not None:
        from trajlab.processing.kinematics.spatial_correction import apply_spatial_correction

        df = apply_spatial_correction(df, params.spatial_correction_profiles)
        corrected_share = float(df[C.SPATIAL_CORRECTED].mean())
    # 2. per vehicle: Savitzky-Golay, and Montanino & Punzo for pos_lon
    use_mp = params.method == "montanino_punzo"
    mp_tracks: dict[Hashable, kinematics_mp.TrackKinematics] = {}
    counters: dict[str, Any] = {}  # Any: counts and the track-end report
    smoothed_dfs = []
    for _, df_veh in df.groupby(C.ID):
        df_veh = df_veh.sort_values(C.TIME).copy()

        # pos_lon increases in the direction of travel (Step 1), so any drop
        # below the running maximum is backward motion.
        pos: FloatArray = df_veh[C.POS_LON].values  # type: ignore[assignment]  # pandas-stubs: .values
        if len(pos) >= 2:
            max_reversal = np.max(np.maximum.accumulate(pos) - pos)
            if max_reversal > params.max_reversal_m:
                continue

        lat_frames, lat_sec = params.smooth_window_frames, params.smooth_window_sec
        if use_mp and params.lateral_smooth_window_sec is not None:
            lat_frames, lat_sec = None, params.lateral_smooth_window_sec
        lon_smooth, lat_smooth, speed_smooth, acc_smooth = apply_kinematic_smoothing(
            x_pos=df_veh[C.POS_LON].values,  # type: ignore[arg-type]  # pandas-stubs: .values
            y_pos=df_veh[C.POS_LAT].values,  # type: ignore[arg-type]  # pandas-stubs: .values
            timestamps=df_veh[C.TIME].values,  # type: ignore[arg-type]  # pandas-stubs: .values
            smooth_window_frames=lat_frames,
            smooth_window_sec=lat_sec,
            poly_order=params.poly_order,
        )
        if use_mp:
            if lat_frames != params.smooth_window_frames or lat_sec != params.smooth_window_sec:
                # The longitudinal Savitzky-Golay result is only a fallback;
                # recompute it with the longitudinal window.
                lon_smooth, _, speed_smooth, acc_smooth = apply_kinematic_smoothing(
                    x_pos=df_veh[C.POS_LON].values,  # type: ignore[arg-type]  # pandas-stubs: .values
                    y_pos=df_veh[C.POS_LAT].values,  # type: ignore[arg-type]  # pandas-stubs: .values
                    timestamps=df_veh[C.TIME].values,  # type: ignore[arg-type]  # pandas-stubs: .values
                    smooth_window_frames=params.smooth_window_frames,
                    smooth_window_sec=params.smooth_window_sec,
                    poly_order=params.poly_order,
                )
            mp_result = _reconstruct_longitudinal(df_veh, params, counters)
            df_veh[C.MP_RECONSTRUCTED] = False
            if mp_result is not None:
                mp_tracks[df_veh[C.ID].iloc[0]] = mp_result
                lon_smooth = mp_result.pos_lon
                speed_smooth = np.abs(mp_result.speed_mps) * C.KMH_PER_MPS
                acc_smooth = mp_result.acceleration
                df_veh[C.MP_RECONSTRUCTED] = mp_result.reconstructed
        df_veh[C.POS_LON] = lon_smooth
        df_veh[C.POS_LAT] = lat_smooth
        df_veh[C.SPEED] = speed_smooth
        df_veh[C.ACCELERATION] = acc_smooth
        smoothed_dfs.append(df_veh)

    # 3. assemble (a GeoDataFrame if the input has a geometry)
    has_geometry = isinstance(df, gpd.GeoDataFrame) and C.GEOMETRY in df.columns
    if not smoothed_dfs:
        empty = gpd.GeoDataFrame(columns=df.columns, geometry=C.GEOMETRY, crs=df.crs) if has_geometry else df.iloc[:0]
        return KinematicsResult(empty, mp_tracks, counters, corrected_share)
    out = pd.concat(smoothed_dfs, ignore_index=True)
    if has_geometry:
        out = gpd.GeoDataFrame(out, geometry=C.GEOMETRY, crs=df.crs)
    mp = params.mp
    if use_mp and mp.trim_track_ends_sec:
        # 4. cut track ends whose acceleration Step 1 left outside its bounds (Step 1 never moves the end positions;
        #    before lanes and neighbors)
        out, report = trim_track_ends(out, mp.trim_track_ends_sec, mp.outlier_decel_min_mps2, mp.outlier_accel_max_mps2)
        out = out.reset_index(drop=True)
        counters["trim_track_ends"] = report
    if use_mp and mp.trim_track_ends_fixed_sec:
        # 5. cut a fixed span at both ends of every track (start-up transient of the zero-phase filter)
        out = trim_track_ends_fixed(out, mp.trim_track_ends_fixed_sec).reset_index(drop=True)
    if use_mp and params.reconstruction:
        from trajlab.processing.kinematics.filters import compute_reconstruction_flags

        # 6. flags of the filter reconstruction
        out = compute_reconstruction_flags(out, params.reconstruction)
    return KinematicsResult(out, mp_tracks, counters, corrected_share)


def _reconstruct_longitudinal(
    df_veh: TrackFrame, params: KinematicsParams, counters: dict[str, Any]
) -> kinematics_mp.TrackKinematics | None:  # Any: counts
    """Reconstruct one vehicle's ``pos_lon`` (Montanino & Punzo 2015 or the filter spec ``params.reconstruction``).

    Args:
        df_veh: Samples of one vehicle with ``id``, ``datum`` and ``pos_lon`` [m], sorted by time.
        params: Step parameters (``mp`` or ``reconstruction``).
        counters: Counters, updated in place.

    Returns:
        The reconstruction, or None (track too short) to fall back to Savitzky-Golay.
    """
    times_ns: npt.NDArray[np.int64] = df_veh[C.TIME].values.astype("datetime64[ns]").astype(np.int64)  # type: ignore[assignment]  # pandas-stubs: .values
    if params.reconstruction:
        from trajlab.processing.kinematics.filters import track_kinematics

        result = track_kinematics(
            times_ns, df_veh[C.POS_LON].to_numpy(dtype=float), params.reconstruction, rate_hz=params.mp.rate_hz
        )
    else:
        result = kinematics_mp.reconstruct_track(
            times_ns, df_veh[C.POS_LON].to_numpy(dtype=float), params.mp, vehicle_id=df_veh[C.ID].iloc[0]
        )
    if result is None:
        counters["vehicles_too_short"] = counters.get("vehicles_too_short", 0) + 1
        return None
    for key, value in result.counters.items():
        counters[key] = counters.get(key, 0) + value
    counters["vehicles"] = counters.get("vehicles", 0) + 1
    return result


__all__ = ["KINEMATICS_METHODS", "KinematicsParams", "KinematicsResult", "reconstruct_kinematics"]
