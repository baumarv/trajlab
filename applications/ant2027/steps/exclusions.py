# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Exclusions for the ANT 2027 paper measures (``inputs/paper_exclusions.json``).

* ``zones``: road sections (recording, direction, s range) whose samples and events are left out (e.g. a camera seam
  with position jumps that bends all lane centres);
* ``off_lane``: vehicles whose median lateral position lies more than ``beyond_outer_lane_centre_m``
  outside the outermost car lane centre (car medians per ``bin_m`` bin) are left out entirely, as vehicles and as
  leaders (a slow vehicle on the hard shoulder would make every passing lane-1 vehicle an in-lane overtaking).

Evaluation only; the pipeline output is not changed.
"""

import json

import numpy as np
import pandas as pd

from common import INPUTS

CONFIG = INPUTS / "paper_exclusions.json"


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def zones_for(recording: str, direction: str, cfg: dict = None) -> list:
    cfg = cfg or load_config()
    return [(z["s_from_m"], z["s_to_m"]) for z in cfg["zones"]
            if z["recording"] == str(recording) and z["direction"] == direction]  # fmt: skip


def in_zones(s: pd.Series, zones: list) -> np.ndarray:
    m = np.zeros(len(s), dtype=bool)
    for a, b in zones:
        m |= ((s >= a) & (s <= b)).to_numpy()
    return m


def off_lane_ids(df: pd.DataFrame, lane_col: str, cfg: dict = None) -> set:
    """Vehicles whose median lateral position lies beyond the outermost car lane centres."""
    cfg = (cfg or load_config())["off_lane"]
    if not cfg.get("enabled", True):
        return set()
    lab = pd.to_numeric(df[lane_col], errors="coerce")
    cars = df[(df["class"] == "Car") & (lab >= 1)]
    if cars.empty:
        return set()
    b = (df["pos_lon"] // cfg["bin_m"]).astype(int)
    cen = cars.groupby([b[cars.index], lab[cars.index]])["pos_lat"].median().unstack()
    lo_lane, hi_lane = cen.columns.min(), cen.columns.max()
    lo = cen[lo_lane].reindex(b).to_numpy()
    hi = cen[hi_lane].reindex(b).to_numpy()
    sign = np.sign(np.nanmedian(cen[lo_lane] - cen[hi_lane])) if hi_lane != lo_lane else 1.0
    lim = cfg["beyond_outer_lane_centre_m"]
    out_lo = (df["pos_lat"].to_numpy() - lo) * sign  # > 0: beyond the lowest lane
    out_hi = (hi - df["pos_lat"].to_numpy()) * sign  # > 0: beyond the highest lane
    r = pd.DataFrame({"id": df["id"].to_numpy(), "lo": out_lo, "hi": out_hi}).groupby("id").median()
    return set(r.index[(r["lo"] > lim) | (r["hi"] > lim)])


def apply(df: pd.DataFrame, recording: str, direction: str, lane_col: str, cfg: dict = None):
    """Returns ``(df without excluded rows, info)``; info: rows dropped by zones, off-lane vehicle ids."""
    cfg = cfg or load_config()
    zones = zones_for(recording, direction, cfg)
    z = in_zones(df["pos_lon"], zones)
    off = off_lane_ids(df, lane_col, cfg)
    keep = ~z & ~df["id"].isin(off).to_numpy()
    return df[keep], {"zone_rows": int(z.sum()), "off_lane_ids": sorted(off), "zones": zones}


def filter_events(ev: pd.DataFrame, recording: str, direction: str, off_ids: set, cfg: dict = None) -> pd.DataFrame:
    """Drops events of off-lane vehicles and events whose position lies in a zone."""
    if ev is None or not len(ev):
        return ev
    e = ev[~ev["id"].isin(off_ids)] if "id" in ev else ev
    zones = zones_for(recording, direction, cfg)
    pos = next((c for c in ("pos_lon_lc", "pos_lon") if c in e.columns), None)
    if zones and pos is not None:
        e = e[~in_zones(e[pos], zones)]
    return e
