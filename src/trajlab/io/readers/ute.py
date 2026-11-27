# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""UTE reader (Ubiquitous Traffic Eyes; Frenet CSV or XLSX, lane offsets and lower edge options).

Main function: ``read_ute``; the helpers place the provider's lane-relative lateral positions in one common frame.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import _road_frame

logger = logging.getLogger(__name__)

#: Vehicles at least this long [m] are ``Truck`` (UTE has no classes).
UTE_HGV_LENGTH_M = 8.0
#: Lane width assumed between two UTE lanes no vehicle was seen to change between (m).
UTE_NOMINAL_LANE_WIDTH_M = 3.5
#: Lateral jumps at a lane change outside this range (m) are not a step to the neighbouring lane: some sites give
#: ramp lanes their own centre line, and a change onto them jumps both laterally and longitudinally.
UTE_LANE_STEP_RANGE_M = (2.5, 5.0)
#: Time origin: the UTE files give the time since the start of the recording only, so a fixed placeholder date
#: keeps the timestamps reproducible.
UTE_BASE_TIMESTAMP = pd.Timestamp("2020-01-01")
#: UTE column (without unit) -> short working name, for the CSV (lateral position to the lane centre line) and the
#: workbook (distances to both lane lines).
UTE_CSV_COLUMNS = {
    "vehicleID": "vid",
    "laneID": "lane",
    "time": "t",
    "longitudinalDistance": "s",
    "lateralDistance": "lat",
    "vehicleLength": "len",
    "vehicleWidth": "wid",
}
UTE_WORKBOOK_COLUMNS = {
    "vehicleID": "vid",
    "laneID": "lane",
    "time": "t",
    "longitudinalDistance": "s",
    "distanceToUpperLaneLine": "up",
    "distanceToLowerLaneLine": "low",
    "vehicleLength": "len",
    "vehicleWidth": "wid",
}


def _ute_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with the UTE column names without their units (``time(s)`` -> ``time``).

    The files order the columns differently, so they are addressed by name.
    """
    return df.rename(columns={c: str(c).split("(")[0] for c in df.columns})


def _ute_lane_offsets(df: pd.DataFrame) -> pd.Series:
    """Place each lane's centre line in a common lateral frame from the jumps of ``lateralDistance``.

    At a change from lane ``k`` to ``k+1`` the distance to the lane centre line jumps by the distance between the two
    centre lines, so ``offset[k+1] - offset[k]`` is the median of ``lat_before - lat_after`` over those changes (and
    of the opposite changes, sign reversed). Only jumps within ``UTE_LANE_STEP_RANGE_M`` count. Pairs without a
    change get the median step of the others (``UTE_NOMINAL_LANE_WIDTH_M`` if there is none); ids are assumed to be
    numbered across the road (verified on six recordings).

    Args:
        df: CSV rows with ``vid``, ``t`` [s], ``lane`` (provider id) and ``lat`` [m].

    Returns:
        Series provider lane id -> lateral offset of its centre line [m], the lowest id at 0.
    """
    d = df.sort_values(["vid", "t"])
    same = d["vid"].to_numpy()[1:] == d["vid"].to_numpy()[:-1]
    lane, lat = d["lane"].to_numpy(), d["lat"].to_numpy()
    k0, k1 = lane[:-1], lane[1:]
    step = (k1 - k0 == 1) | (k1 - k0 == -1)
    jump = np.where(k1 > k0, lat[:-1] - lat[1:], lat[1:] - lat[:-1])  # offset[higher] - offset[lower]
    ok = same & step & (np.abs(jump) >= UTE_LANE_STEP_RANGE_M[0]) & (np.abs(jump) <= UTE_LANE_STEP_RANGE_M[1])
    pairs = pd.DataFrame({"low": np.minimum(k0, k1)[ok], "jump": jump[ok]}).groupby("low")["jump"].median()
    ids = np.sort(df["lane"].unique())
    default = float(pairs.median()) if len(pairs) else UTE_NOMINAL_LANE_WIDTH_M
    offsets, pos = {}, 0.0
    for i, k in enumerate(ids):
        if i > 0:
            gap = int(k - ids[i - 1])
            pos += sum(float(pairs.get(ids[i - 1] + j, default)) for j in range(gap))
        offsets[k] = pos
    return pd.Series(offsets)


def _ute_lane_profile(df: pd.DataFrame, bin_m: float = 25.0, min_n: int = 20) -> np.ndarray:
    """Return per row the lateral position of the vehicle's lane reference line, varying along s.

    Used by ``read_ute(..., lane_offsets="profile")``:

    * workbook (``up`` / ``low``): the width of lane ``k`` per ``bin_m`` section is the median of ``up + low`` of its
      samples there; lane ``k``'s lower line lies at the sum of the widths of the lanes below it in that section;
    * CSV (``lat``): the offset between neighbouring lanes per section is the median jump of ``lateralDistance`` at
      the lane changes there (as ``_ute_lane_offsets``, but per section).

    Sections without enough samples take the lane's (pair's) overall median; the profiles are smoothed by a running
    median over three sections and interpolated linearly between the section centres. The constant variant leaves
    steps at lane changes where the real lane widths vary along the road (e.g. weaving sections).

    Args:
        df: Rows with ``vid``, ``t`` [s], ``lane``, ``s`` [m] and either ``lat`` [m] (CSV) or ``up`` / ``low`` [m]
            (workbook).
        bin_m: Section length along ``s`` [m].
        min_n: Minimum samples (or lane changes) of a section for its own median.

    Returns:
        Float array, one value [m] per row of ``df`` (in the order of ``df``).
    """
    d = df.sort_values(["vid", "t"])
    k = np.floor(df["s"].to_numpy(dtype=float) / bin_m).astype(int)
    bins = np.arange(k.min(), k.max() + 1)
    ids = np.sort(df["lane"].unique())

    def profile(values: pd.Series, keys: np.ndarray, default: float) -> pd.Series:
        """Return the median of ``values`` per section on ``bins``, smoothed by a running median over three sections.

        Sections with fewer than ``min_n`` values take the overall median of ``values``.

        Args:
            values: Lane widths or lateral jumps at the lane changes [m].
            keys: Section index of each value (``floor(s / bin_m)``).
            default: Value used when ``values`` is empty [m].

        Returns:
            One value per section of ``bins`` [m].
        """
        g = pd.DataFrame({"k": keys, "v": values.to_numpy()}).groupby("k")["v"].agg(["median", "size"])
        prof = g["median"].where(g["size"] >= min_n).reindex(bins)
        prof = prof.fillna(float(values.median()) if len(values) else default)
        return prof.rolling(3, center=True, min_periods=1).median()

    if "lat" not in df.columns:  # workbook
        widths = {lane: profile((df["up"] + df["low"])[df["lane"] == lane], k[df["lane"].to_numpy() == lane], UTE_NOMINAL_LANE_WIDTH_M)  # noqa: E501
                  for lane in ids}  # fmt: skip
        lower = {}
        acc = pd.Series(0.0, index=bins)
        for lane in ids:
            lower[lane] = acc.copy()
            acc = acc + widths[lane]
        return _interp_profiles(lower, df["lane"].to_numpy(), df["s"].to_numpy(dtype=float), bins, bin_m)
    same = d["vid"].to_numpy()[1:] == d["vid"].to_numpy()[:-1]
    lane, lat = d["lane"].to_numpy(), d["lat"].to_numpy()
    k0, k1 = lane[:-1], lane[1:]
    step = np.abs(k1 - k0) == 1
    jump = np.where(k1 > k0, lat[:-1] - lat[1:], lat[1:] - lat[:-1])
    ok = same & step & (np.abs(jump) >= UTE_LANE_STEP_RANGE_M[0]) & (np.abs(jump) <= UTE_LANE_STEP_RANGE_M[1])
    kd = np.floor(d["s"].to_numpy(dtype=float)[1:] / bin_m).astype(int)
    J = pd.DataFrame({"low": np.minimum(k0, k1)[ok], "k": kd[ok], "jump": jump[ok]})
    default = float(J["jump"].median()) if len(J) else UTE_NOMINAL_LANE_WIDTH_M
    offsets, acc = {}, pd.Series(0.0, index=bins)
    for i, ln in enumerate(ids):
        if i > 0:
            for j in range(int(ln - ids[i - 1])):
                sub = J[J["low"] == ids[i - 1] + j]
                acc = acc + (profile(sub["jump"], sub["k"].to_numpy(), default) if len(sub) else default)
        offsets[ln] = acc.copy()
    return _interp_profiles(offsets, df["lane"].to_numpy(), df["s"].to_numpy(dtype=float), bins, bin_m)


def _interp_profiles(
    prof: Mapping[int, pd.Series], lanes: np.ndarray, s: np.ndarray, bins: np.ndarray, bin_m: float
) -> np.ndarray:
    """Return per row the lane's profile value at ``s``, linearly interpolated between the section centres.

    Piecewise constant sections would add steps at every section border.

    Args:
        prof: Lane id -> profile value per section (indexed by section number).
        lanes: Lane id per row.
        s: Longitudinal position per row [m].
        bins: Section numbers of the profiles.
        bin_m: Section length [m].

    Returns:
        Float array, one value per row (0 for lanes without a profile).
    """
    out = np.zeros(len(s))
    centres = (bins + 0.5) * bin_m
    for ln, p in prof.items():
        m = lanes == ln
        out[m] = np.interp(s[m], centres, p.reindex(bins).to_numpy(dtype=float))
    return out


#: ``read_ute(lower_edge="auto")`` warns when the smaller median switch step exceeds this share of the larger one.
UTE_EDGE_AMBIGUOUS = 0.5


def _ute_switch_step(df: pd.DataFrame, lat: np.ndarray) -> float:
    """Return the median absolute step of ``lat`` [m] where a vehicle's provider lane changes; ``inf`` without any.

    ``df`` (with ``vid`` and ``lane``) is sorted by vehicle and time; ``lat`` holds one value per row.
    """
    vid, lane = df["vid"].to_numpy(), df["lane"].to_numpy()
    switch = (vid[1:] == vid[:-1]) & (lane[1:] != lane[:-1])
    return float(np.median(np.abs(np.diff(lat)[switch]))) if switch.any() else float("inf")


def read_ute(
    path: Path | str,
    lanes: Sequence[int] | None = None,
    lane_gt: Mapping[int, int] | None = None,
    base_timestamp: pd.Timestamp = UTE_BASE_TIMESTAMP,
    lane_offsets: Literal["profile", "constant"] = "profile",
    lower_edge: Literal["auto", "low", "up"] = "auto",
) -> gpd.GeoDataFrame:
    """Read one UTE recording, road-aligned, 30 Hz: a Frenet workbook (``frenet-up.xlsx``) or a ``frenet.csv``.

    The workbook has one sheet per lane. ``pos_lon`` from ``longitudinalDistance`` along the direction of travel
    (the sign is taken from the median displacement of the vehicles). ``pos_lat``:

    * workbook: lane ``k``'s lower line lies at the sum of the median widths (``distanceToUpperLaneLine +
      distanceToLowerLaneLine`` per lane) of the lanes below it, plus the vehicle's distance to its lower line;
    * CSV: ``lateralDistance`` is the distance to the centre line of the vehicle's lane, so it jumps by a lane
      width at every lane change; each lane's centre line is placed from those jumps (``_ute_lane_offsets``).

    A file may hold both directions of a road, each with its own ``laneID`` range: ``lanes`` keeps one of them.
    ``lane_gt`` maps the provider's ``laneID`` to the internal lane numbers (1 = rightmost main lane, 0 =
    auxiliary lane, -1 = neither, e.g. the outer lane of a two-lane ramp); ids it does not name become -1, and
    ``pos_lat`` is then oriented to grow with it (to the left). Without it ``lane_gt`` = ``laneID``, assuming
    lane 1 is the rightmost lane (VERIFY per site). UTE has no classes: vehicles of at least 8 m length are
    ``Truck``, the others ``Car`` (``class_provider = "length rule"``). Rows without a position or lane are dropped,
    as are duplicate ``(vehicleID, time)`` rows.

    Args:
        path: The workbook or the CSV.
        lanes: Provider lane ids to keep (one direction of travel); all when None.
        lane_gt: Provider lane id -> internal lane number.
        base_timestamp: Time origin.
        lane_offsets: ``"profile"`` (default; per 25-m section, interpolated, ``_ute_lane_profile``; removes the
            steps at lane changes where lane widths vary along the road) or ``"constant"`` (one width / offset per
            lane, as above; the default up to v1.0).
        lower_edge: Workbook only: the column measured from the lane line on the side of the lower lane ids,
            ``"low"`` (``distanceToLowerLaneLine``; the default up to v1.0), ``"up"`` (on SQM-N-4 the "lower"
            line lies on the side of the higher lane ids; with ``"low"`` the position jumps by two lane widths at
            every lane change) or ``"auto"`` (default: the one with the smaller median step at the lane switches,
            ``_ute_switch_step``; a warning is logged when the smaller step exceeds ``UTE_EDGE_AMBIGUOUS`` = half of
            the larger one or there are no lane switches, and ``attrs["lower_edge_auto"]`` records both steps).

    Returns:
        Road-aligned ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of
        ``docs/readers.md``) with ``lane_gt`` and ``lane_provider``; ``attrs`` ``frame_rate = 30.0``, ``n_lanes``
        (lanes >= 1 of ``lane_gt``, else the number of provider lanes), ``lane_widths_m`` (lane width or centre-line
        step per provider lane [m]) and, with ``lower_edge="auto"`` on a workbook, ``lower_edge_auto``.
    """
    path = Path(path)
    df = _read_ute_table(path)
    if lanes is not None:
        df = df[df["lane"].isin(list(lanes))]
    df = df.sort_values(["vid", "t"]).drop_duplicates(["vid", "t"])
    disp = df.groupby("vid")["s"].agg(lambda s: s.iloc[-1] - s.iloc[0]).median()
    sign = 1.0 if disp >= 0 else -1.0
    edge_note = None
    if "lat" in df.columns:
        lat, width = _ute_csv_lateral(df, lane_offsets)
    else:
        lat, width, edge_note = _ute_workbook_lateral(df, lane_offsets, lower_edge, path.name)
    lat, gt = _ute_orient_to_lane_gt(df, lat, lane_gt)
    out = pd.DataFrame(
        {
            C.ID: df["vid"].astype(np.int64).to_numpy(),
            C.TIME: base_timestamp + pd.to_timedelta(df["t"].to_numpy(), unit="s"),
            C.POS_LON: sign * df["s"].to_numpy(dtype=float),
            C.POS_LAT: lat,
            C.CLASS: np.where(df["len"] >= UTE_HGV_LENGTH_M, "Truck", "Car"),
            C.CLASS_PROVIDER: "length rule",
            C.LENGTH: df["len"].to_numpy(dtype=float),
            C.WIDTH: df["wid"].to_numpy(dtype=float),
            C.LANE_GT: gt,
            C.LANE_PROVIDER: df["lane"].to_numpy(),
        }
    )
    n_lanes = len(set(gt[gt >= 1].tolist())) if lane_gt is not None else int(df["lane"].nunique())
    attrs: dict[str, Any] = {"frame_rate": 30.0, "n_lanes": n_lanes, "lane_widths_m": width.round(2).to_dict()}
    if edge_note is not None:
        attrs["lower_edge_auto"] = edge_note
    return _road_frame(out, "UTE", attrs)


def _read_ute_table(path: Path) -> pd.DataFrame:
    """Read a UTE CSV or workbook with short column names; rows without a position or lane are dropped.

    Args:
        path: The workbook (one sheet per lane) or the CSV.

    Returns:
        Rows with ``vid``, ``lane`` (int), ``t`` [s], ``s`` [m], ``len`` / ``wid`` [m] and ``lat`` [m] (CSV) or
        ``up`` / ``low`` [m] (workbook).
    """
    if path.suffix.lower() == ".csv":
        df = _ute_columns(pd.read_csv(path)).rename(columns=UTE_CSV_COLUMNS)
    else:
        sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
        df = _ute_columns(pd.concat(sheets.values(), ignore_index=True)).rename(columns=UTE_WORKBOOK_COLUMNS)
    position = ["s", "lat"] if "lat" in df.columns else ["s", "up", "low"]
    missing = df[position + ["lane"]].isna().any(axis=1)
    if missing.any():  # YTDJ-3 has 20 rows without a lateral distance
        logger.info(f"{path.name}: {int(missing.sum())} rows without a position or lane dropped")
        df = df[~missing]
    df["lane"] = df["lane"].astype(np.int64)
    return df


def _ute_csv_lateral(df: pd.DataFrame, lane_offsets: Literal["profile", "constant"]) -> tuple[np.ndarray, pd.Series]:
    """Return the lateral position of the CSV rows in one common frame: lane centre-line offset plus ``lat``.

    Args:
        df: CSV rows with ``vid``, ``t`` [s], ``lane``, ``s`` [m] and ``lat`` [m], sorted by vehicle and time.
        lane_offsets: ``"profile"`` (``_ute_lane_profile``) or ``"constant"`` (``_ute_lane_offsets``).

    Returns:
        The lateral position per row [m] and the centre-line step per provider lane [m].
    """
    offsets = _ute_lane_offsets(df)
    width = offsets.diff().abs().dropna()
    base = _ute_lane_profile(df) if lane_offsets == "profile" else df["lane"].map(offsets).to_numpy(dtype=float)
    return (base + df["lat"].to_numpy(dtype=float)).astype(float), width


def _ute_workbook_lateral(
    df: pd.DataFrame,
    lane_offsets: Literal["profile", "constant"],
    lower_edge: Literal["auto", "low", "up"],
    name: str,
) -> tuple[np.ndarray, pd.Series, dict[str, Any] | None]:
    """Return the lateral position of the workbook rows: lower line of the lane plus the distance to it.

    Args:
        df: Workbook rows with ``vid``, ``t`` [s], ``lane``, ``s`` [m] and ``up`` / ``low`` [m], sorted by vehicle
            and time.
        lane_offsets: ``"profile"`` (``_ute_lane_profile``) or ``"constant"`` (median lane widths).
        lower_edge: ``"low"``, ``"up"`` or ``"auto"`` (see ``read_ute``).
        name: File name for the log messages.

    Returns:
        The lateral position per row [m], the median width per provider lane [m] and, with ``lower_edge="auto"``,
        the chosen edge with both median switch steps (else None).
    """
    width = (df["up"] + df["low"]).groupby(df["lane"]).median().sort_index()
    lower_line = width.cumsum() - width
    base = _ute_lane_profile(df) if lane_offsets == "profile" else df["lane"].map(lower_line).to_numpy(dtype=float)
    edge_note = None
    if lower_edge == "auto":
        steps = {e: _ute_switch_step(df, base + df[e].to_numpy(dtype=float)) for e in ("low", "up")}
        lower_edge = "up" if steps["up"] < steps["low"] else "low"
        lo, hi = sorted(steps.values())
        msg = f"{name}: lower_edge auto -> {lower_edge} (median switch step low {steps['low']:.2f} m, up {steps['up']:.2f} m)"  # noqa: E501
        if not np.isfinite(hi) or lo > UTE_EDGE_AMBIGUOUS * hi:
            # no lane switches, or both conventions jump alike: the choice is not supported by the data
            logger.warning(msg + "; ambiguous, set lower_edge explicitly for this site")
        else:
            logger.info(msg)
        edge_note = {"lower_edge": lower_edge, "switch_step_low_m": steps["low"], "switch_step_up_m": steps["up"]}
    lat = (base + df["up" if lower_edge == "up" else "low"].to_numpy(dtype=float)).astype(float)
    return lat, width, edge_note


def _ute_orient_to_lane_gt(
    df: pd.DataFrame, lat: np.ndarray, lane_gt: Mapping[int, int] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Map the provider lanes to ``lane_gt`` and orient ``lat`` to grow with it (to the left).

    Args:
        df: Rows with ``lane`` (provider lane id).
        lat: Lateral position per row [m].
        lane_gt: Provider lane id -> internal lane number (ids it does not name become -1); None keeps the
            provider ids and ``lat`` as they are.

    Returns:
        The (possibly mirrored) lateral position per row [m] and ``lane_gt`` per row.
    """
    if lane_gt is None:
        return lat, df["lane"].to_numpy()
    gt = df["lane"].map(lambda k: lane_gt.get(int(k), -1)).astype(np.int64).to_numpy()
    named = gt >= 0
    centre = pd.Series(lat[named]).groupby(gt[named]).median()
    if len(centre) > 1 and np.corrcoef(centre.index.to_numpy(dtype=float), centre.to_numpy())[0, 1] < 0:
        lat = -lat
    return lat, gt
