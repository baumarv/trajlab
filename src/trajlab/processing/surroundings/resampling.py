# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Resample trajectories from the native frame rate onto a common output time grid (Step 8)."""

from __future__ import annotations

import logging
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import EPS, require_columns
from trajlab.typing import TrackFrame

if TYPE_CHECKING:
    from trajlab.processing.kinematics.montanino_punzo import TrackKinematics

logger = logging.getLogger(__name__)

#: Columns interpolated linearly in time. All other columns take the value of
#: the nearest native sample.
CONTINUOUS_COLUMNS = (
    C.POS_LON,
    C.POS_LAT,
    C.SPEED,
    C.ACCELERATION,
    C.UTM_X,
    C.UTM_Y,
    C.POS_LAT_RAW,
    C.Y_CORRECTION,
    C.POS_LON_REF,
)

#: Every column name defined in conventions.py. Known columns that are not in
#: CONTINUOUS_COLUMNS (lanes, flags, class, length, neighbour IDs, ...) take
#: the nearest native sample; columns outside this set are "unknown" and follow
#: the dtype rule.
KNOWN_COLUMNS = frozenset(
    value for name, value in vars(C).items() if name.isupper() and isinstance(value, str) and "/" not in value
)


def _resampling_rules(
    df: TrackFrame,
    id_col: str,
    time_col: str,
    geom_col: str | None,
    interpolate_columns: Iterable[str] | None,
    nearest_columns: Iterable[str] | None,
    drop_columns: Iterable[str] | None,
) -> tuple[list[str], list[str], list[str]]:
    """Decide per column whether it is interpolated, taken from the nearest sample or dropped.

    Args:
        df: Trajectory points (only the columns and dtypes are used).
        id_col: Column of the vehicle ID.
        time_col: Column of the time stamp.
        geom_col: Geometry column of a GeoDataFrame; None for a plain DataFrame.
        interpolate_columns: Columns forced to linear interpolation (must be numeric).
        nearest_columns: Columns forced to the nearest native sample.
        drop_columns: Columns to leave out (missing ones are ignored).

    Returns:
        ``(interpolate, nearest, drop)`` column lists (ID, time and geometry columns are in none of them).

    Raises:
        ValueError: If a column of ``interpolate_columns`` is not numeric.
    """
    interpolate_columns = set(interpolate_columns or [])
    nearest_columns = set(nearest_columns or [])
    drop = [c for c in (drop_columns or []) if c in df.columns and c not in (id_col, time_col, geom_col)]
    interpolate, nearest, unknown_interp, unknown_nearest = [], [], [], []
    for col in df.columns:
        if col in (id_col, time_col, geom_col) or col in drop:
            continue
        dtype = df[col].dtype
        is_number = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
        if col in interpolate_columns:
            if not is_number:
                raise ValueError(f"resampling.interpolate_columns: column {col!r} ({dtype}) is not numeric")
            interpolate.append(col)
        elif col in nearest_columns:
            nearest.append(col)
        elif col in CONTINUOUS_COLUMNS and is_number:
            interpolate.append(col)
        elif col in KNOWN_COLUMNS:
            nearest.append(col)
        elif pd.api.types.is_float_dtype(dtype):
            interpolate.append(col)
            unknown_interp.append(col)
        else:
            nearest.append(col)
            unknown_nearest.append(col)
    if unknown_interp or unknown_nearest:
        logger.info(
            "resample_to_output_grid: columns unknown to the pipeline - interpolated linearly (float): "
            f"{unknown_interp}; nearest native sample (int/bool/text/category/datetime): {unknown_nearest}"
        )
    if drop:
        logger.info(f"resample_to_output_grid: dropped columns {drop}")
    return interpolate, nearest, drop


def _to_ns(times: pd.Series) -> npt.NDArray[np.int64]:
    """Return time stamps as int64 nanoseconds since the epoch (UTC for tz-aware input)."""
    if times.dt.tz is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    return times.dt.as_unit("ns").to_numpy().astype("datetime64[ns]").astype(np.int64)


def _from_ns(ns: npt.NDArray[np.int64], like: pd.Series) -> pd.Series:
    """Build time stamps from int64 nanoseconds with the time zone and unit of ``like``."""
    out = pd.Series(pd.to_datetime(ns, unit="ns"))
    if like.dt.tz is not None:
        out = out.dt.tz_localize("UTC").dt.tz_convert(like.dt.tz)
    return out.dt.as_unit(like.dt.unit)


def resample_to_output_grid(
    df: TrackFrame,
    rate_hz: float | None = 10.0,
    id_col: str = C.ID,
    time_col: str = C.TIME,
    interpolate_columns: Iterable[str] | None = None,
    nearest_columns: Iterable[str] | None = None,
    drop_columns: Iterable[str] | None = None,
) -> TrackFrame:
    """Resample all trajectories onto one common time grid.

    The grid is ``t0 + k / rate_hz`` with the same ``t0`` for every vehicle:
    the global minimum timestamp floored to a whole multiple of the grid step
    (counted from the Unix epoch, so grids of different recordings line up).
    Each vehicle keeps only the grid points inside its own observed time
    span; nothing is extrapolated.

    * Continuous columns (``CONTINUOUS_COLUMNS``: positions, speed,
      acceleration, UTM coordinates, alignment terms) are interpolated
      linearly in time.
    * The other columns the pipeline knows (lane IDs, flags, class, length,
      orientation, IDs of neighbours, ...) take the value of the nearest
      native sample.
    * Columns the pipeline does not know follow their dtype: floating-point
      columns are interpolated linearly in time (so e.g. a ``time_sec``
      column stays consistent with ``datum``); integer, boolean, string,
      categorical and datetime columns take the nearest native sample. The
      rule chosen for each unknown column is logged at INFO level.
    * ``interpolate_columns``, ``nearest_columns`` and ``drop_columns`` override
      these rules for the named columns.
    * The geometry is rebuilt from ``utm_x``/``utm_y`` when both are present,
      otherwise it is taken from the nearest native sample (ties go to the
      earlier sample).
    * Duplicate (vehicle, time) rows are dropped (first kept) with a warning.

    Args:
        df: Trajectory points at the native frame rate. Not modified.
        rate_hz: Output rate [Hz]; None returns an unchanged copy.
        id_col: Column of the vehicle ID.
        time_col: Column of the time stamp (naive or tz-aware datetimes).
        interpolate_columns: Columns to interpolate linearly regardless of the rules above (must be numeric).
        nearest_columns: Columns to take from the nearest native sample.
        drop_columns: Columns to leave out of the result.

    Returns:
        A new DataFrame (GeoDataFrame if the input is one) with the same columns (minus the dropped ones), one row
        per vehicle and grid point, sorted by ``[id_col, time_col]``. Vehicles whose span contains no grid point
        are dropped with a log message.

    Raises:
        ValueError: If ``rate_hz`` is not positive or a column of ``interpolate_columns`` is not numeric.
    """
    if rate_hz is None or df.empty:
        return df.copy()
    if rate_hz <= 0:
        raise ValueError(f"rate_hz must be positive, got {rate_hz}")

    step_ns = int(round(C.NS_PER_S / rate_hz))
    times_ns = _to_ns(df[time_col])
    t0_ns = (times_ns.min() // step_ns) * step_ns

    work = pd.DataFrame(df).copy()
    work["_t_ns"] = times_ns
    n_dup = int(work.duplicated([id_col, "_t_ns"]).sum())
    if n_dup:
        logger.warning(f"resample_to_output_grid: dropping {n_dup} duplicate ({id_col}, {time_col}) rows.")
        work = work.drop_duplicates([id_col, "_t_ns"], keep="first")
    work = work.sort_values([id_col, "_t_ns"], kind="stable")

    is_geo = isinstance(df, gpd.GeoDataFrame) and df.geometry.name in df.columns
    geom_col: Any = df.geometry.name if is_geo else None  # Any: geometry column name (Hashable in pandas-stubs)
    continuous, nearest, dropped = _resampling_rules(
        df,
        id_col,
        time_col,
        geom_col,
        interpolate_columns,
        nearest_columns,
        drop_columns,
    )
    rebuild_geometry = is_geo and C.UTM_X in continuous and C.UTM_Y in continuous
    if geom_col is not None:
        nearest.append(geom_col)

    pieces = []
    n_dropped = 0
    for vid, g in work.groupby(id_col, sort=False):
        t = g["_t_ns"].to_numpy()
        k_first = -((t0_ns - t[0]) // step_ns)  # ceil((t[0] - t0) / step)
        k_last = (t[-1] - t0_ns) // step_ns
        if k_last < k_first:
            n_dropped += 1
            continue
        grid = t0_ns + np.arange(k_first, k_last + 1, dtype=np.int64) * step_ns

        out = {id_col: np.full(len(grid), vid, dtype=object if g[id_col].dtype == object else g[id_col].dtype)}  # type: ignore[arg-type]  # pandas dtype
        # Interpolate relative to the first sample to keep float precision.
        t_rel = (t - t[0]).astype(np.float64)
        grid_rel = (grid - t[0]).astype(np.float64)
        for col in continuous:
            values = g[col].to_numpy(dtype=np.float64)
            valid = ~np.isnan(values)
            if valid.sum() >= 2:
                out[col] = np.interp(grid_rel, t_rel[valid], values[valid])
            elif valid.sum() == 1:
                out[col] = np.full(len(grid), values[valid][0])
            else:
                out[col] = np.full(len(grid), np.nan)

        # Nearest native sample (ties go to the earlier one).
        right = np.clip(np.searchsorted(t, grid, side="left"), 0, len(t) - 1)
        left = np.clip(right - 1, 0, len(t) - 1)
        use_left = np.abs(grid - t[left]) <= np.abs(t[right] - grid)
        nearest_idx = np.where(use_left, left, right)
        for col in nearest:
            out[col] = g[col].to_numpy()[nearest_idx]
        out["_t_ns"] = grid
        pieces.append(pd.DataFrame(out))

    if n_dropped:
        logger.info(f"resample_to_output_grid: {n_dropped} vehicles span no grid point and were dropped.")
    if not pieces:
        return df.iloc[0:0].copy()

    res = pd.concat(pieces, ignore_index=True)
    for col in nearest + [id_col]:
        if col in df.columns and col != geom_col:
            try:
                res[col] = res[col].astype(df[col].dtype)
            except (TypeError, ValueError):
                pass
    res[time_col] = _from_ns(res.pop("_t_ns").to_numpy(), df[time_col]).to_numpy()
    res[time_col] = res[time_col].astype(df[time_col].dtype)
    res = res[[c for c in df.columns if c in res.columns and c not in dropped]]

    if is_geo:
        geometry = (
            gpd.points_from_xy(res[C.UTM_X], res[C.UTM_Y]) if rebuild_geometry else gpd.GeoSeries(res[geom_col]).values
        )
        res = gpd.GeoDataFrame(res.drop(columns=[geom_col]), geometry=geometry, crs=df.crs)
        res = res[[c for c in df.columns if c in res.columns and c not in dropped]]
    return res.sort_values([id_col, time_col], kind="stable").reset_index(drop=True)


@dataclass(frozen=True, eq=False)
class ResamplingResult:
    """Result of ``resample_tracks``.

    Attributes:
        tracks: The samples on the output grid.
        rows_from_mp_grid: Number of output rows that took the Montanino & Punzo grid values; None if they were not
            used (no reconstruction given, or another rate).
    """

    tracks: TrackFrame
    rows_from_mp_grid: int | None = None


def resample_tracks(
    tracks: TrackFrame,
    *,
    rate_hz: float = 10.0,
    interpolate_columns: Iterable[str] = (),
    nearest_columns: Iterable[str] = (),
    drop_columns: Iterable[str] = (),
    mp_tracks: Mapping[Hashable, TrackKinematics] | None = None,
    mp_rate_hz: float = 10.0,
) -> ResamplingResult:
    """Put all trajectories on one common output grid; take the Montanino & Punzo grid values where they exist.

    Entry function of the output grid of page 10 of the pipeline steps 01-10
    (``docs/pipeline/10_output_grid_surroundings.md``). Requires the columns ``id`` and ``datum``; numeric columns
    are interpolated, labels taken from the nearest sample (``resample_to_output_grid``). With ``mp_tracks`` (the
    ``KinematicsResult.mp_tracks`` of ``reconstruct_kinematics``) at the same rate, ``pos_lon``, ``speed``,
    ``acceleration`` and ``mp_reconstructed`` come from the reconstruction grid instead of a round trip grid ->
    native -> grid. The preset ``drone_hgv_paper`` keeps the native rate (no resampling).

    Example:
        >>> import trajlab
        >>> from trajlab.processing.surroundings import resample_tracks
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = trajlab.run_pipeline(raw[raw["orientation"] > 0], ref_east)
        >>> on_grid = resample_tracks(tracks, rate_hz=10.0).tracks

    Args:
        tracks: Samples. Not modified.
        rate_hz: Output rate [Hz]. Defaults to 10.0.
        interpolate_columns: Columns forced to linear interpolation.
        nearest_columns: Columns forced to the nearest sample.
        drop_columns: Columns dropped.
        mp_tracks: Vehicle ID -> its Montanino & Punzo reconstruction; None or empty for none.
        mp_rate_hz: Rate [Hz] of the reconstruction grid; its values are used only if it equals ``rate_hz``.
            Defaults to 10.0.

    Returns:
        The samples on the output grid and the number of rows taken from the reconstruction grid.
    """
    if tracks.empty:
        return ResamplingResult(tracks=tracks)
    require_columns(tracks, (C.ID, C.TIME), "resample_tracks")
    # 1. the common grid
    out = resample_to_output_grid(
        tracks,
        rate_hz=rate_hz,
        interpolate_columns=interpolate_columns,
        nearest_columns=nearest_columns,
        drop_columns=drop_columns,
    )
    # 2. the Montanino & Punzo grid values, where the grids coincide
    if not mp_tracks or out.empty or abs(rate_hz - mp_rate_hz) > EPS:
        return ResamplingResult(tracks=out)
    return ResamplingResult(tracks=out, rows_from_mp_grid=_write_mp_grid_values(out, mp_tracks))


def _write_mp_grid_values(
    df: TrackFrame,
    results: Mapping[Hashable, Any],  # Any: TrackKinematics, its grid arrays set with grid_ns
) -> int:
    """Write the Montanino & Punzo grid values into the resampled output (in place); return the rows written.

    The reconstruction runs on whole multiples of ``1 / mp_rate_hz`` and the
    output grid on whole multiples of ``1 / rate_hz`` (both
    counted from the Unix epoch), so with equal rates every output row of a
    reconstructed vehicle has its grid value, except at most one row at each
    track end (partial bins, left out by ``mp_bin_to_grid``); those keep the
    resampled native values. This avoids the round trip grid -> native ->
    grid for ``pos_lon``, ``speed``, ``acceleration`` and ``mp_reconstructed``.
    """
    t_ns = _to_ns(df[C.TIME])
    matched = 0
    for vid, idx in df.groupby(C.ID).indices.items():
        res = results.get(vid)
        if res is None or res.grid_ns is None:
            continue
        pos = np.searchsorted(res.grid_ns, t_ns[idx])
        pos = np.clip(pos, 0, len(res.grid_ns) - 1)
        hit = res.grid_ns[pos] == t_ns[idx]
        if not hit.any():
            continue
        rows, g = df.index[idx[hit]], pos[hit]
        df.loc[rows, C.POS_LON] = res.grid_pos_lon[g]
        df.loc[rows, C.SPEED] = np.abs(res.grid_speed_mps[g]) * C.KMH_PER_MPS
        df.loc[rows, C.ACCELERATION] = res.grid_acceleration[g]
        if C.MP_RECONSTRUCTED in df.columns:
            df.loc[rows, C.MP_RECONSTRUCTED] = res.grid_reconstructed[g]
        matched += int(hit.sum())
    return matched


__all__ = ["CONTINUOUS_COLUMNS", "KNOWN_COLUMNS", "ResamplingResult", "resample_to_output_grid", "resample_tracks"]
