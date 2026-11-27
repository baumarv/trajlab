# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Estimate a spatially fixed longitudinal position error per lane (time-half cross-validation) and correct it.

Drone recordings stitched from orthophotos or georeferenced with a lens model can carry a position error that is
fixed in space: every vehicle passing a place is shifted by about the same amount along the road. Differentiated
twice it looks like braking and accelerating at fixed places. The error is estimated per recording, direction and
lane (one call per pipeline run, i.e. one recording and direction):

1. per vehicle, the 10-Hz residual of ``pos_lon`` around a cubic 4-s Savitzky-Golay trend (the noise band; the
   first and last 2 s are dropped), located at the trend position;
2. per lane, the profile p(s) = mean residual per ``s`` bin of width w; w is chosen from ``widths`` by
   cross-validation over time: the profile of the first half of the recording predicts the residuals of the second
   half and vice versa, and the mean held-out explained variance R2_cv is maximised;
3. a lane is corrected only if it has enough data (``min_samples`` residual samples and ``min_vehicles`` vehicles in
   each half) and the held-out R2 exceeds ``r2_min`` in **both** directions. Every other lane keeps its positions;
   its status says why.

``apply_spatial_correction`` subtracts p(s) from ``pos_lon`` for the corrected lanes and writes the flag column
``spatial_corrected`` (False on uncorrected lanes and outside the profiles). Lanes are found from ``pos_lat`` with
the lateral bands stored in the profile table, so the correction can run before lanes are assigned (Step 3).

Checks against real behaviour (leftmost lane, traffic-state halves, cars vs HGVs) are dataset studies and stay
outside this module.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from trajlab import conventions as C
from trajlab.typing import TrackFrame

#: Candidate bin widths [m] of the error profile.
WIDTHS_M = (2.0, 5.0, 10.0, 20.0)
#: Lane status: profile reproducible in both time halves, positions corrected.
STATUS_CORRECTED = "corrected"
#: Lane status: too few samples or vehicles in a time half.
STATUS_LITTLE_DATA = "insufficient data"
#: Lane status: held-out explained variance not above ``r2_min`` in both directions.
STATUS_NOT_REPRODUCIBLE = "not reproducible"


def residuals(
    df: TrackFrame, lane_col: str, rate_hz: float = 10.0, trend_s: float = 4.0, edge_s: float = 2.0
) -> pd.DataFrame:
    """Return the residuals of ``pos_lon`` around a smooth trend on a regular grid for all vehicles in ``df``.

    Each vehicle is averaged onto a ``rate_hz`` grid; vehicles with gaps on the grid or too few grid samples are
    skipped. The residual is signed along the vehicle's direction of motion and located at the trend position.

    Args:
        df: Frame with ``id``, ``datum``, ``pos_lon``, ``pos_lat`` and ``lane_col`` (raw, not smoothed positions).
        lane_col: Lane per row; rows with a lane below 1 (or not numeric) are dropped.
        rate_hz: Grid rate [Hz].
        trend_s: Window of the cubic Savitzky-Golay trend [s].
        edge_s: Time dropped at both track ends [s].

    Returns:
        Columns ``vid``, ``t_s`` (grid time since the first sample of ``df`` [s]), ``s`` (trend position [m]),
        ``r`` (residual [m]), ``lane`` and ``lat`` (mean ``pos_lat`` [m]).
    """
    win = int(round(trend_s * rate_hz)) | 1
    edge = int(round(edge_s * rate_hz))
    rows = []
    t_all = pd.to_datetime(df[C.TIME])
    t0 = t_all.min()
    for vid, g in df.assign(_t=(t_all - t0).dt.total_seconds()).groupby(C.ID, sort=False):
        g = g.sort_values("_t")
        k = np.round(g["_t"].to_numpy() * rate_hz).astype(np.int64)
        G = pd.DataFrame({"k": k, "s": g[C.POS_LON].to_numpy(dtype=float), "lat": g[C.POS_LAT].to_numpy(dtype=float),
                          "lane": g[lane_col].to_numpy()}).groupby("k").agg({"s": "mean", "lat": "mean", "lane": "first"})  # fmt: skip  # noqa: E501
        if len(G) < max(win + 2 * edge, 3 * win) or np.any(np.diff(G.index.to_numpy()) != 1):
            continue
        s = G["s"].to_numpy()
        trend = savgol_filter(s, win, 3)
        sign = 1.0 if s[-1] >= s[0] else -1.0
        # binned by the trend, not by the noisy position (which would sort the noise into the bins)
        part = pd.DataFrame(
            {
                "vid": vid,
                "t_s": G.index.to_numpy() / rate_hz,
                "s": trend,
                "r": sign * (s - trend),
                "lane": G["lane"].to_numpy(),
                "lat": G["lat"].to_numpy(),
            }
        )
        rows.append(part.iloc[edge:-edge])
    if not rows:
        return pd.DataFrame(columns=["vid", "t_s", "s", "r", "lane", "lat"])
    R = pd.concat(rows, ignore_index=True)
    return R[pd.to_numeric(R["lane"], errors="coerce").fillna(-1) >= 1]


def _profile(R: pd.DataFrame, w: float) -> pd.Series:
    """Return the mean residual per ``s`` bin of width ``w`` [m] (index: bin number ``floor(s / w)``)."""
    return R.groupby(np.floor(R["s"] / w).astype(np.int64))["r"].mean()


def _r2(R: pd.DataFrame, prof: pd.Series, w: float) -> float:
    """Return the share of the residual variance of ``R`` explained by the profile ``prof`` (bins without it: 0)."""
    pred = np.floor(R["s"] / w).astype(np.int64).map(prof).fillna(0.0)
    var = float(np.var(R["r"]))
    return float(1 - np.var(R["r"] - pred) / var) if var > 0 else 0.0


def estimate_spatial_bias(
    df: TrackFrame,
    lane_col: str,
    *,
    widths: Sequence[float] = WIDTHS_M,
    r2_min: float = 0.05,
    min_samples: int = 2000,
    min_vehicles: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate the spatial error profiles of one recording and direction.

    Args:
        df: Raw positions with lanes (see ``residuals``).
        lane_col: Lane column.
        widths: Candidate bin widths [m].
        r2_min: Minimum held-out explained variance in both directions of the time-half cross-validation.
        min_samples: Minimum 10-Hz residual samples per lane and half.
        min_vehicles: Minimum vehicles per lane and half.

    Returns:
        ``(profiles, lanes)``: ``profiles`` with ``lane``, ``s_bin`` (bin number ``floor(s / width_m)``),
        ``width_m`` [m], ``p`` [m], ``lat_lo`` / ``lat_hi`` (lateral band of the lane [m], halfway to the
        neighbouring lane centres) and ``corrected``, for every lane with enough data (``p`` from all data);
        ``lanes`` with one row per lane: ``lane``, ``n``, ``n_vehicles``, ``width_m``, ``r2_first_to_second``,
        ``r2_second_to_first``, ``r2_cv``, ``status`` (``STATUS_*``).
    """
    R = residuals(df, lane_col)
    if R.empty:
        return pd.DataFrame(columns=["lane", "s_bin", "width_m", "p", "lat_lo", "lat_hi", "corrected"]), pd.DataFrame(
            columns=["lane", "status"]
        )
    t_mid = float(R["t_s"].median())
    centres = R.groupby("lane")["lat"].median().sort_values()
    mids = (centres.to_numpy()[1:] + centres.to_numpy()[:-1]) / 2
    lo = dict(zip(centres.index, np.r_[-np.inf, mids]))
    hi = dict(zip(centres.index, np.r_[mids, np.inf]))
    lane_rows, prof_rows = [], []
    for lane, L in R.groupby("lane"):
        A, B = L[L["t_s"] < t_mid], L[L["t_s"] >= t_mid]
        rec = {"lane": lane, "n": len(L), "n_vehicles": int(L["vid"].nunique())}
        if min(len(A), len(B)) < min_samples or min(A["vid"].nunique(), B["vid"].nunique()) < min_vehicles:
            rec.update(
                width_m=np.nan,
                r2_first_to_second=np.nan,
                r2_second_to_first=np.nan,
                r2_cv=np.nan,
                status=STATUS_LITTLE_DATA,
            )
            lane_rows.append(rec)
            continue
        scores = [(w, _r2(B, _profile(A, w), w), _r2(A, _profile(B, w), w)) for w in widths]
        w, ab, ba = max(scores, key=lambda x: x[1] + x[2])
        ok = ab > r2_min and ba > r2_min
        rec.update(
            width_m=w,
            r2_first_to_second=ab,
            r2_second_to_first=ba,
            r2_cv=0.5 * (ab + ba),
            status=STATUS_CORRECTED if ok else STATUS_NOT_REPRODUCIBLE,
        )
        lane_rows.append(rec)
        p = _profile(L, w)
        prof_rows.append(
            pd.DataFrame(
                {
                    "lane": lane,
                    "s_bin": p.index.to_numpy(),
                    "width_m": w,
                    "p": p.to_numpy(),
                    "lat_lo": lo[lane],
                    "lat_hi": hi[lane],
                    "corrected": ok,
                }
            )
        )
    profiles = (
        pd.concat(prof_rows, ignore_index=True)
        if prof_rows
        else pd.DataFrame(columns=["lane", "s_bin", "width_m", "p", "lat_lo", "lat_hi", "corrected"])
    )
    return profiles, pd.DataFrame(lane_rows)


def apply_spatial_correction(df: TrackFrame, profiles: pd.DataFrame) -> TrackFrame:
    """Subtract the error profile ``p(s)`` from ``pos_lon`` on the corrected lanes.

    The lane of a row comes from its ``pos_lat`` and the lateral bands of ``profiles``. Rows outside a corrected
    lane or outside the profile keep their position.

    Args:
        df: Samples with ``pos_lon`` and ``pos_lat`` [m].
        profiles: Profiles of ``estimate_spatial_bias``.

    Returns:
        A copy of ``df`` with corrected ``pos_lon`` and the flag column ``spatial_corrected``.
    """
    out = df.copy()
    out[C.SPATIAL_CORRECTED] = False
    P = profiles[profiles["corrected"].astype(bool)]
    if P.empty:
        return out
    lat = out[C.POS_LAT].to_numpy(dtype=float)
    s = out[C.POS_LON].to_numpy(dtype=float)
    shift = np.zeros(len(out))
    hit = np.zeros(len(out), dtype=bool)
    for lane, Pl in P.groupby("lane"):
        rows = (lat >= Pl["lat_lo"].iloc[0]) & (lat < Pl["lat_hi"].iloc[0])
        w = float(Pl["width_m"].iloc[0])
        p = pd.Series(Pl["p"].to_numpy(), index=Pl["s_bin"].to_numpy())
        b = np.floor(s[rows] / w).astype(np.int64)
        v = pd.Series(b).map(p).to_numpy(dtype=float)
        idx = np.flatnonzero(rows)
        known = np.isfinite(v)
        shift[idx[known]] = v[known]
        hit[idx[known]] = True
    out[C.POS_LON] = s - shift
    out[C.SPATIAL_CORRECTED] = hit
    return out
