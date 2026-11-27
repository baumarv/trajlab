# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Diagnose and model the perspective (relief-displacement) bias of tall vehicles.

Plain-language background:

Drone videos are taken from a few hundred metres with a slightly oblique
view. The tracker reports the centre of each vehicle's bounding box in the
image. For a tall object, the image of its upper part is displaced away from
the point on the ground right below the camera (the *nadir*), roughly in
proportion to ``object height / flight height x horizontal distance from the
nadir`` (relief displacement). A 4 m high truck therefore appears shifted
sideways (and along the road) compared with a car in the same lane.

Model:

The displacement of the box centre of class ``c`` is ``dp = kappa_c * (p -
c)``, with ``c`` the camera's ground position and ``kappa_c = h_eff,c / H``
(effective height of the box centre over flight height). Relative to cars
(``kappa_car = 0`` by definition) and in Frenet coordinates on a near-straight
segment:

* lateral: ``dd = kappa * (d - d_c)``: roughly constant along the road, but
  different per lane;
* longitudinal: ``ds = kappa * (s - s_c)``: linear in ``s``, zero at the
  nadir ``s_c``.

With two or more lanes, ``kappa`` and ``d_c`` follow from the per-lane
lateral offsets by least squares (``fit_lateral_model``). ``s_c`` cannot be
identified from lateral offsets; without a known camera position only a
bound on the longitudinal error is reported (``longitudinal_bound``).

References: Sanchez Morales et al., Accuracy characterization of the vehicle
state estimation from aerial imagery (arXiv:2005.06314); Pancsics et al.
(2024), VISAPP; Fonod et al. (2025), Transportation Research Part C,
doi:10.1016/j.trc.2025.105205.

Conventions: ``pos_lon`` (``s``) [m] along the travel direction, ``pos_lat`` (``d``) [m] to the left; lane 1 is
the rightmost main lane.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.analysis.quality.lane_metrics import HGV_CLASSES, MOTORCYCLE_CLASSES, class_group
from trajlab.typing import TrackFrame

#: Numerical guard: a slope ``|kappa|`` at most this is treated as zero.
EPS = 1e-9
#: Metres per kilometre (the trend ``beta`` is per km).
M_PER_KM = 1000.0


def class_offsets(
    df: TrackFrame,
    lat_col: str = C.POS_LAT_RAW,
    lane_col: str = C.LANE_FIXED,
    bin_m: float = 50.0,
    min_points: int = 30,
    hgv_classes: tuple[str, ...] = HGV_CLASSES,
) -> pd.DataFrame:
    """Return the median lateral position of each class group relative to cars, per lane and ``bin_m`` bin.

    Only main-lane rows that are neither changing lane nor in a lateral
    excursion count. Class groups: ``car`` (reference), ``hgv``;
    motorcycles are left out. A (lane, bin) needs at least ``min_points``
    car rows and ``min_points`` rows of the class.

    Args:
        df: Projected rows with ``pos_lon``, ``lat_col``, ``lane_col`` and ``class`` (all rows count as cars
            without it); ``is_changing_lane`` and ``is_lateral_excursion`` are used if present.
        lat_col: Column of the lateral position [m] (default: before any perspective correction).
        lane_col: Column of the lane.
        bin_m: Bin length along ``pos_lon`` [m].
        min_points: Minimum number of rows per (lane, bin) of cars and of the class.
        hgv_classes: Class labels (lower case) that form the ``hgv`` group.

    Returns:
        One row per (lane, bin, group) with ``lane``, ``bin`` (bin centre [m]), ``group``, ``d_car`` (median car
        position [m]), ``delta`` (class median minus car median [m]) and ``n`` (rows of the class).
    """
    d = df[[lane_col, C.POS_LON, lat_col]].copy()
    d["group"] = df[C.CLASS].map(lambda c: class_group(c, hgv_classes, MOTORCYCLE_CLASSES)) if C.CLASS in df else "car"
    ok = d[lane_col] >= C.FIRST_MAIN_LANE
    for flag in (C.IS_CHANGING_LANE, C.IS_LATERAL_EXCURSION):
        if flag in df.columns:
            ok &= ~df[flag].fillna(False).astype(bool)
    d = d[ok & (d["group"] != "motorcycle")]
    d["bin"] = (np.floor(d[C.POS_LON] / bin_m) + 0.5) * bin_m
    med = d.groupby([lane_col, "bin", "group"])[lat_col].agg(["median", "size"]).reset_index()
    cars = med[(med["group"] == "car") & (med["size"] >= min_points)].set_index([lane_col, "bin"])["median"]
    rows = []
    lane: Any  # Any: index levels of the iterrows label
    b: Any
    group: Any
    for (lane, b, group), r in med[med["group"] != "car"].set_index([lane_col, "bin", "group"]).iterrows():  # type: ignore[misc]  # pandas-stubs: label is Hashable
        if r["size"] >= min_points and (lane, b) in cars.index:
            rows.append({"lane": int(lane), "bin": b, "group": group, "d_car": cars.loc[(lane, b)],
                         "delta": r["median"] - cars.loc[(lane, b)], "n": int(r["size"])})  # fmt: skip
    return pd.DataFrame(rows, columns=["lane", "bin", "group", "d_car", "delta", "n"])


def summarise_offsets(offsets: pd.DataFrame, group: str = "hgv") -> dict[str, Any]:  # Any: counts, floats, a list
    """Summarise magnitude, sign and consistency of the offsets of one class group.

    Args:
        offsets: Output of ``class_offsets``.
        group: Class group to summarise.

    Returns:
        A dict with ``bins``, ``median_offset_m`` [m], ``iqr_m`` (25 % and 75 % quantiles [m]),
        ``sign_consistency`` (share of bins with the sign of the median; 0 for a zero median) and per lane
        ``median_offset_lane_<k>`` [m]; only ``bins`` (0), ``median_offset_m`` and ``sign_consistency`` (NaN) if the
        group has no bin.
    """
    o = offsets[offsets["group"] == group]
    if o.empty:
        return {"bins": 0, "median_offset_m": np.nan, "sign_consistency": np.nan}
    med = float(o["delta"].median())
    out = {
        "bins": int(len(o)),
        "median_offset_m": med,
        "iqr_m": [float(o["delta"].quantile(0.25)), float(o["delta"].quantile(0.75))],
        "sign_consistency": float((np.sign(o["delta"]) == np.sign(med)).mean()) if med != 0 else 0.0,
    }
    for lane, g in o.groupby("lane"):
        out[f"median_offset_lane_{lane}"] = float(g["delta"].median())
    return out


def fit_lateral_model(offsets: pd.DataFrame, group: str = "hgv") -> dict[str, float]:
    """Fit ``delta = kappa * (d_car - d_c) + beta * (s - s_mean)`` by least squares.

    Written as ``delta = kappa * d_car + b0 + beta * (s - s_mean)`` with
    ``d_c = -b0 / kappa``; observations weighted by ``sqrt(n)``. Needs at
    least two lanes and four bins.

    Args:
        offsets: Output of ``class_offsets``.
        group: Class group to fit.

    Returns:
        A dict with ``kappa`` [-], ``d_c_m`` [m] (NaN for ``|kappa| <= 1e-9``), ``beta_per_km`` (trend of
        the offset along the road [m/km]; a clear trend means a curved road or a camera not where the model
        assumes), ``rmse_m`` [m], ``n_bins``, ``n_lanes`` and ``s_mean_m`` [m]; if not identifiable, NaN for the
        fitted values and no ``s_mean_m``.
    """
    o = offsets[offsets["group"] == group]
    n_lanes = o["lane"].nunique() if len(o) else 0
    nan = {"kappa": np.nan, "d_c_m": np.nan, "beta_per_km": np.nan, "rmse_m": np.nan, "n_bins": len(o),
           "n_lanes": n_lanes}  # fmt: skip
    if n_lanes < 2 or len(o) < 4:
        return nan
    s_mean = float(o["bin"].mean())
    a = np.column_stack([o["d_car"], np.ones(len(o)), (o["bin"] - s_mean) / M_PER_KM])
    w = np.sqrt(o["n"].to_numpy(dtype=float))
    coef, *_ = np.linalg.lstsq(a * w[:, None], o["delta"].to_numpy() * w, rcond=None)
    kappa, b0, beta = coef
    resid = o["delta"].to_numpy() - a @ coef
    return {
        "kappa": float(kappa),
        "d_c_m": float(-b0 / kappa) if abs(kappa) > EPS else np.nan,
        "beta_per_km": float(beta),
        "rmse_m": float(np.sqrt(np.mean(resid**2))),
        "n_bins": int(len(o)),
        "n_lanes": int(n_lanes),
        "s_mean_m": s_mean,
    }


def longitudinal_bound(kappa: float, s_min: float, s_max: float, s_c: float | None = None) -> dict[str, Any]:
    """Return the longitudinal displacement ``kappa * (s - s_c)`` of the class at the two ends of the section.

    Without a known camera position ``s_c`` is assumed at the centre of the
    section; the values are then a plausible magnitude, not a correction.
    A car following an HGV (or the reverse) sees its clearance biased by the
    same amount.

    Args:
        kappa: Perspective factor of the class [-].
        s_min: Start of the section [m].
        s_max: End of the section [m].
        s_c: Longitudinal position of the camera's ground point [m]; None assumes the centre of the section.

    Returns:
        A dict with ``s_c_m`` [m], ``ds_start_m`` and ``ds_end_m`` [m] and ``assumed`` (bool).
    """
    assumed = s_c is None
    s_c = (s_min + s_max) / 2 if s_c is None else s_c
    return {"s_c_m": s_c, "ds_start_m": kappa * (s_min - s_c), "ds_end_m": kappa * (s_max - s_c), "assumed": assumed}
