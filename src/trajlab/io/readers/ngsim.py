# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""NGSIM reader (I-80, US-101; feet to metres, provider lanes renumbered from the right).

Main functions: ``read_ngsim`` (original data), ``read_ngsim_relabelled`` (lane-level re-extraction) and
``read_ngsim_reconstructed`` (Montanino-Punzo reconstruction, longitudinal only).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import FT, _road_frame

logger = logging.getLogger(__name__)

#: Number of main lanes per site (higher provider lane numbers are the auxiliary lane or ramps).
NGSIM_MAIN_LANES = {"i-80": 6, "us-101": 5}
#: NGSIM ``v_Class`` -> canonical class.
NGSIM_CLASSES = {1: "Motorcycle", 2: "Car", 3: "Truck"}
#: Column names of the whitespace-separated original files.
NGSIM_COLUMNS = [
    "Vehicle_ID",
    "Frame_ID",
    "Total_Frames",
    "Global_Time",
    "Local_X",
    "Local_Y",
    "Global_X",
    "Global_Y",
    "v_Length",
    "v_Width",
    "v_Class",
    "v_Vel",
    "v_Acc",
    "Lane_ID",
    "Preceding",
    "Following",
    "Space_Headway",
    "Time_Headway",
]
#: Data rows of a CSV export truncated by a spreadsheet program.
EXCEL_MAX_ROWS = 1_048_575
#: Time of frame 0 of the Montanino-Punzo reconstruction, which gives frame numbers only: the start of the I-80
#: period 4:00-4:15 pm on 13 April 2005.
NGSIM_RECONSTRUCTED_BASE_TIMESTAMP = pd.Timestamp("2005-04-13 16:00")


def read_ngsim(path: Path | str, site: str | None = None) -> gpd.GeoDataFrame:
    """Read one NGSIM vehicle-trajectory file (I-80 or US-101), road-aligned, feet -> metres.

    Reads the original whitespace-separated ``trajectories-*.txt`` or a CSV export with the NGSIM column names.
    CSV exports with exactly 1 048 575 data rows were truncated by a spreadsheet program; the reader then switches
    to the ``.txt`` file next to it if present (and warns otherwise). Duplicate ``(Vehicle_ID, Global_Time)`` rows
    are dropped.

    ``Local_Y`` is along the road, ``Local_X`` the distance from the left edge (lane 1 = leftmost). ``lane_gt``:
    provider lanes renumbered from the right (I-80: lanes 1-6 main, 7 on-ramp -> 0; US-101: lanes 1-5 main,
    6 auxiliary -> 0, 7/8 ramps -> -1). The provider lanes contain known errors (Coifman & Li 2017).
    ``attrs["auxiliary_lane_zones"]``: the extent of the auxiliary lane (1-99 % quantiles of its ``pos_lon``, only
    with at least 100 samples), ready for ``lanes.auxiliary_lane_zones`` (without it the auxiliary lane is counted
    as lane 1 and all lanes shift by one in that section).

    Args:
        path: ``.txt`` (original) or ``.csv`` of one 15-minute period.
        site: ``"i-80"`` or ``"us-101"``; None: the first site name contained in the path, else ``"i-80"``.

    Returns:
        Road-aligned ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of
        ``docs/readers.md``, ``datum`` from ``Global_Time`` [ms]) with ``lane_gt`` and ``lane_provider``; ``attrs``
        ``frame_rate = 10.0``, ``n_lanes``, ``site`` and ``auxiliary_lane_zones``.
    """
    path = Path(path)
    site = (site or next((s for s in NGSIM_MAIN_LANES if s in str(path).lower()), "i-80")).lower()
    n_main = NGSIM_MAIN_LANES[site]
    df = _read_ngsim_table(path).drop_duplicates(["Vehicle_ID", "Global_Time"])
    lane = df["Lane_ID"].to_numpy()
    gt = _lanes_from_right(lane, n_main)
    out = pd.DataFrame(
        {
            C.ID: df["Vehicle_ID"].astype(np.int64).to_numpy(),
            C.TIME: pd.to_datetime(df["Global_Time"].to_numpy(), unit="ms"),
            C.POS_LON: FT * df["Local_Y"].to_numpy(dtype=float),
            C.POS_LAT: -FT * df["Local_X"].to_numpy(dtype=float),
            C.CLASS: [NGSIM_CLASSES.get(int(c), "Other") for c in df["v_Class"]],
            C.CLASS_PROVIDER: df["v_Class"].to_numpy(),
            C.LENGTH: FT * df["v_Length"].to_numpy(dtype=float),
            C.WIDTH: FT * df["v_Width"].to_numpy(dtype=float),
            C.LANE_GT: gt.astype(np.int64),
            C.LANE_PROVIDER: lane.astype(np.int64),
        }
    )
    gdf = _road_frame(out, f"NGSIM {site}")
    aux = gdf.loc[gdf[C.LANE_GT] == 0, C.POS_LON]
    zones = []
    if len(aux) >= 100:  # extent of the provider's auxiliary/on-ramp lane (1-99 % of its samples), for the site config
        zones = [{"lon_start": float(aux.quantile(0.01)), "lon_end": float(aux.quantile(0.99)),
                  "kind": "on_ramp" if site == "i-80" else "acceleration"}]  # fmt: skip
    gdf.attrs.update({"frame_rate": 10.0, "n_lanes": n_main, "site": site, "auxiliary_lane_zones": zones})
    return gdf


def _read_ngsim_table(path: Path) -> pd.DataFrame:
    """Read the columns of an NGSIM file used by ``read_ngsim``: the original ``.txt`` or a CSV export.

    A CSV export with ``EXCEL_MAX_ROWS`` data rows was truncated by a spreadsheet program; the ``.txt`` file next to
    it is read instead if present (with a warning either way).

    Args:
        path: ``.txt`` (whitespace-separated, without header) or ``.csv`` with the NGSIM column names.

    Returns:
        The NGSIM columns ``Vehicle_ID``, ``Global_Time``, ``Local_X``, ``Local_Y``, ``v_Length``, ``v_Width``,
        ``v_Class`` and ``Lane_ID``, as in the file (feet, ms).
    """
    cols = ["Vehicle_ID", "Global_Time", "Local_X", "Local_Y", "v_Length", "v_Width", "v_Class", "Lane_ID"]
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, usecols=cols)
        if len(df) != EXCEL_MAX_ROWS:
            return df
        txt = path.with_suffix(".txt")
        if not txt.exists():
            logger.warning(f"{path.name}: {EXCEL_MAX_ROWS} rows, probably truncated by a spreadsheet program")
            return df
        logger.warning(f"{path.name}: {EXCEL_MAX_ROWS} rows (spreadsheet-truncated); reading {txt.name}")
        path = txt
    return pd.read_csv(path, sep=r"\s+", header=None, names=NGSIM_COLUMNS, usecols=cols)


def _lanes_from_right(lane: np.ndarray, n_main: int) -> np.ndarray:
    """Renumber NGSIM lanes counted from the left to the pipeline convention.

    Args:
        lane: Provider lane per row (1 = leftmost).
        n_main: Number of main lanes.

    Returns:
        Lane per row: main lanes from the right (1 = rightmost), lane ``n_main + 1`` (auxiliary lane or on-ramp) 0,
        all others -1.
    """
    return np.where(lane <= n_main, n_main - lane + 1, np.where(lane == n_main + 1, 0, -1))


#: Lane-level re-extraction of NGSIM I-80 by Coifman & Li (2024, TR-C 158:104416; 0400-0415, all 7 cameras).
#: The format is not known yet: the adapter maps columns given by the user onto the internal format.
NGSIM_RELABELLED_COLUMNS = {"id": "Vehicle_ID", "time": "Global_Time", "lon": "Local_Y", "lat": "Local_X",
                            "lane": "Lane_ID", "length": "v_Length", "width": "v_Width", "class": "v_Class"}  # fmt: skip  # noqa: E501


def read_ngsim_relabelled(
    path: Path | str,
    columns: Mapping[str, str] | None = None,
    time_unit: Literal["D", "s", "ms", "us", "ns"] | None = "ms",
    length_unit_m: float = FT,
    lane_from_left: bool = True,
    n_main_lanes: int = 6,
    sep: str | None = None,
) -> gpd.GeoDataFrame:
    r"""Read a lane-level re-extraction of NGSIM (e.g. Coifman & Li 2024).

    The data are not publicly distributed; available from the authors.

    Args:
        path: Table with one row per vehicle and time step.
        columns: Mapping of the roles ``id``, ``time``, ``lon``, ``lat``, ``lane`` (required) and ``length``,
            ``width``, ``class`` (optional) to the file's column names; defaults to the NGSIM names
            (``NGSIM_RELABELLED_COLUMNS``). ``lat`` may be missing (lane labels only): ``pos_lat`` is then NaN.
        time_unit: Unit of the time column as a ``pd.to_datetime`` unit code: ``"ms"`` [ms] (NGSIM ``Global_Time``,
            milliseconds since the Unix epoch), ``"s"`` [s], ``"us"`` [µs], ``"ns"`` [ns] or ``"D"`` [d]; ``None`` for
            parseable timestamps.
        length_unit_m: Metres per unit of positions and dimensions [m] (feet by default).
        lane_from_left: Lane numbers count from the left (NGSIM); they are renumbered from the right (lanes above
            ``n_main_lanes``: ``n_main_lanes + 1`` -> 0, others -1). False: lanes up to ``n_main_lanes`` are kept,
            others -1.
        n_main_lanes: Main lanes (I-80: 6).
        sep: Column separator passed to ``pd.read_csv`` (``None``: separator detected by pandas' sniffer;
            ``r"\s+"`` for whitespace).

    Returns:
        Road-aligned ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of
        ``docs/readers.md``; ``class`` is ``"Other"`` without a class column, ``length`` NaN without a length column)
        with ``lane_gt`` (renumbered) and ``lane_provider``; duplicate ``(id, datum)`` rows dropped. Without a
        ``lat`` column a GeoDataFrame without geometry, ``pos_lon`` shifted to start at 0 and
        ``attrs["coordinates"] = "labels only"``. The ``width`` role is not read.

    Raises:
        KeyError: If a required column (``id``, ``time``, ``lon``, ``lane``) is missing.
    """
    cols = {**NGSIM_RELABELLED_COLUMNS, **(columns or {})}
    df = pd.read_csv(path, sep=sep) if sep is None else pd.read_csv(path, sep=sep, engine="python")
    missing = [r for r in ("id", "time", "lon", "lane") if cols[r] not in df.columns]
    if missing:
        raise KeyError(f"columns for {missing} not found; pass columns={{role: name}} (available: {list(df.columns)})")
    lane = df[cols["lane"]].to_numpy()
    if lane_from_left:
        gt = _lanes_from_right(lane, n_main_lanes)
    else:
        gt = np.where(lane <= n_main_lanes, lane, -1)
    t = pd.to_datetime(df[cols["time"]], unit=time_unit) if time_unit else pd.to_datetime(df[cols["time"]])
    has_lat = cols["lat"] in df.columns
    out = pd.DataFrame(
        {
            C.ID: df[cols["id"]].astype(np.int64).to_numpy(),
            C.TIME: t.to_numpy(),
            C.POS_LON: length_unit_m * df[cols["lon"]].to_numpy(dtype=float),
            C.POS_LAT: -length_unit_m * df[cols["lat"]].to_numpy(dtype=float) if has_lat else np.nan,
            C.CLASS: [NGSIM_CLASSES.get(int(c), "Other") for c in df[cols["class"]]]
            if cols["class"] in df
            else "Other",
            C.LENGTH: length_unit_m * df[cols["length"]].to_numpy(dtype=float) if cols["length"] in df else np.nan,
            C.LANE_GT: gt.astype(np.int64),
            C.LANE_PROVIDER: lane,
        }
    ).drop_duplicates([C.ID, C.TIME])
    if has_lat:
        return _road_frame(out, "NGSIM relabelled")
    out[C.POS_LON] = out[C.POS_LON] - out[C.POS_LON].min()
    gdf = gpd.GeoDataFrame(out.sort_values([C.ID, C.TIME]).reset_index(drop=True))
    gdf.attrs.update({"coordinates": "labels only", "source": "NGSIM relabelled"})
    return gdf


def read_ngsim_reconstructed(
    path: Path | str, base_timestamp: pd.Timestamp = NGSIM_RECONSTRUCTED_BASE_TIMESTAMP
) -> pd.DataFrame:
    """Read the Montanino-Punzo reconstruction of NGSIM I-80 (``RECONSTRUCTED trajectories-*.csv``).

    Longitudinal only: no lateral position, hence no geometry. For kinematic comparisons only.

    Args:
        path: The reconstructed CSV.
        base_timestamp: Timestamp of frame 0 (10 Hz frames).

    Returns:
        Plain DataFrame with ``id``, ``datum``, ``pos_lon`` [m], ``speed`` [km/h] and ``acceleration`` [m/s^2] (the
        reconstruction's own), ``length`` [m], ``class`` (canonical), ``lane_provider`` and ``id_front`` (leader id,
        NaN without leader).
    """
    df = pd.read_csv(path)
    return pd.DataFrame(
        {
            C.ID: df["Vehicle_ID"].astype(np.int64),
            C.TIME: base_timestamp + pd.to_timedelta(df["Frame_ID"] / 10.0, unit="s"),
            C.POS_LON: FT * df["Local_Y"],
            C.SPEED: FT * df["Mean_Speed"] * C.KMH_PER_MPS,
            C.ACCELERATION: FT * df["Mean_Accel"],
            C.LENGTH: FT * df["Vehicle_Length"],
            C.CLASS: [NGSIM_CLASSES.get(int(c), "Other") for c in df["Vehicle_Class_ID"]],
            C.LANE_PROVIDER: df["Lane_ID"],
            C.ID_FRONT: df["Leader_ID"].where(df["Leader_ID"] > 0),
        }
    )
