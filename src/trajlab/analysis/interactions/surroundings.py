# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Surrounding vehicles of every trajectory point: the six neighbours on the own and the two adjacent lanes."""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np

from trajlab import conventions as C
from trajlab.processing.reference_line.projection import check_pos_lon_increasing


def compute_surroundings(
    df: pd.DataFrame,
    datetime_col: str = C.TIME,
    time_col_seconds: str | None = None,
    lane_col: str = C.LANE,
    x_col: str = C.POS_LON,
    v_col: str = C.SPEED,
    id_col: str = C.ID,
    length_col: str = C.LENGTH,
    default_length_m: float = C.DEFAULT_VEHICLE_LENGTH_M,
    tie_tolerance_m: float = C.SIDE_BY_SIDE_TOLERANCE_M,
) -> pd.DataFrame:
    """Find the surrounding vehicles of every trajectory point.

    For each vehicle and timestamp, identifies the closest lead and following vehicle in the same lane and the two
    adjacent lanes, yielding six surrounding positions: ``front``, ``rear``, ``front_left``, ``rear_left``,
    ``front_right``, ``rear_right``. By convention ``*_left`` is lane + 1 and ``*_right`` lane - 1, so vehicles in
    lane 1 see lane-0 (auxiliary-lane) vehicles as right neighbours. "Front" is the direction of increasing
    ``pos_lon`` (the direction of travel after the alignment step).

    Uses ``pandas.merge_asof`` on the longitudinal position axis, grouped by the *exact* timestamp and the lane, so
    neighbours are only taken from the same instant. The input must therefore be time-synchronous across vehicles,
    e.g. the output of ``resample_to_output_grid``. Each ``(id, time)`` pair must be unique. Unassigned points
    (lane ``-1``) get no neighbours and are nobody's neighbour.

    Tie rule: a vehicle in an adjacent lane whose ``pos_lon`` differs from the subject's by at most
    ``tie_tolerance_m`` (i.e. exactly side by side) is a *rear* neighbour, never a front one; its
    ``clearance_rear_*`` is then negative, which signals the overlap. In the same lane such a tie is a conflict and
    is excluded, as is the subject itself.

    Args:
        df: Trajectory points with vehicle ID, timestamp, lane, longitudinal position and speed (``TrackFrame``
            columns by default). Not modified.
        datetime_col: Name of the datetime timestamp column.
        time_col_seconds: Optional name of a time column to use as the time key instead of ``datetime_col``, e.g.
            seconds [s] or an integer step index; only equality of its values is used (no unit needed). It is used
            as is (not rounded) and kept in the output.
        lane_col: Column containing integer lane IDs.
        x_col: Longitudinal position column [m].
        v_col: Speed column [km/h].
        id_col: Vehicle identity column.
        length_col: Vehicle bounding-box length column [m]. If missing, it is filled with ``default_length_m`` in
            the returned copy.
        default_length_m: Vehicle length used when ``length_col`` is missing [m].
        tie_tolerance_m: Longitudinal distance up to which an adjacent-lane vehicle counts as side by side (rear
            neighbour) [m].

    Returns:
        A copy of the input, sorted by time and ID, with 24 additional columns (6 positions x 4 measures; the
        surroundings columns of ``docs/output_format.md``), where ``<pos>`` is one of the six positions:

        - ``id_<pos>``: vehicle ID of the neighbour (NaN if there is none).
        - ``headway_<pos>``: centre-to-centre longitudinal distance [m].
        - ``clearance_<pos>``: bumper-to-bumper distance, the headway minus half the length of each vehicle [m].
        - ``rel_speed_<pos>``: speed of the neighbour minus that of the subject [km/h] (positive = neighbour
            faster).

    Raises:
        ValueError: If ``(id, time)`` is not unique; also raised by ``check_pos_lon_increasing`` if ``pos_lon``
            does not increase in the direction of travel.
    """
    time_key = time_col_seconds if time_col_seconds is not None else datetime_col
    res_df = df.copy()
    if length_col not in res_df.columns:
        res_df[length_col] = default_length_m

    duplicated = res_df.duplicated([id_col, time_key])
    if duplicated.any():
        raise ValueError(
            f"compute_surroundings needs unique ({id_col}, {time_key}) pairs, found "
            f"{int(duplicated.sum())} duplicates. Resample to a common grid first "
            f"(resample_to_output_grid)."
        )

    # "front" is the direction of increasing x: pos_lon increases in the
    # direction of travel by convention (established in the alignment step).
    check_pos_lon_increasing(res_df, "compute_surroundings", lon_col=x_col, time_col=datetime_col)

    res_df = res_df.sort_values(x_col)

    is_assigned = res_df[lane_col] >= C.AUX_LANE
    df_target = res_df.loc[is_assigned, [time_key, lane_col, x_col, v_col, id_col, length_col]].copy()
    df_target.columns = [time_key, "target_lane", "target_x", "target_v", "target_id", "target_length"]

    positions: dict[str, dict[str, Any]] = {  # Any: lane offset (int) and merge direction (str)
        "front": {"offset": 0, "dir": "forward"},
        "rear": {"offset": 0, "dir": "backward"},
        "front_left": {"offset": C.LEFT_LANE_OFFSET, "dir": "forward"},
        "rear_left": {"offset": C.LEFT_LANE_OFFSET, "dir": "backward"},
        "front_right": {"offset": C.RIGHT_LANE_OFFSET, "dir": "forward"},
        "rear_right": {"offset": C.RIGHT_LANE_OFFSET, "dir": "backward"},
    }

    # Unassigned rows query a lane that does not exist.
    no_lane = np.iinfo(np.int64).min
    for pos, params in positions.items():
        query_lane = (res_df[lane_col] + params["offset"]).astype(np.int64)
        res_df["_query_lane"] = np.where(is_assigned, query_lane, no_lane)

        if params["offset"] == 0:
            # Same lane: a tie is a conflict and the subject must not match
            # itself, so exact matches are excluded in both directions.
            res_df["_query_x"] = res_df[x_col]
            exact = False
        else:
            # Adjacent lane: shift the query by the tie tolerance, so that
            # "front" is strictly beyond x + tol and "rear" includes ties.
            res_df["_query_x"] = res_df[x_col] + tie_tolerance_m
            exact = params["dir"] == "backward"

        merged = pd.merge_asof(
            res_df,
            df_target.astype({"target_lane": np.int64}),
            left_on="_query_x",
            right_on="target_x",
            left_by=[time_key, "_query_lane"],
            right_by=[time_key, "target_lane"],
            direction=params["dir"],
            allow_exact_matches=exact,
        )

        res_df[f"id_{pos}"] = merged["target_id"].values

        if params["dir"] == "forward":
            res_df[f"headway_{pos}"] = merged["target_x"].values - res_df[x_col].values  # type: ignore[operator]  # pandas-stubs type .values as ExtensionArray | ndarray
        else:
            res_df[f"headway_{pos}"] = res_df[x_col].values - merged["target_x"].values  # type: ignore[operator]  # pandas-stubs type .values as ExtensionArray | ndarray

        res_df[f"clearance_{pos}"] = res_df[f"headway_{pos}"] - (
            res_df[length_col].values / 2 + merged["target_length"].values / 2  # type: ignore[operator]  # pandas-stubs type .values as ExtensionArray | ndarray
        )
        res_df[f"rel_speed_{pos}"] = merged["target_v"].values - res_df[v_col].values  # type: ignore[operator]  # pandas-stubs type .values as ExtensionArray | ndarray

    return res_df.drop(columns=["_query_lane", "_query_x"]).sort_values([time_key, id_col]).reset_index(drop=True)


calculate_surroundings = compute_surroundings  # alias for code that predates the rename; not public
