# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Lane assignment step by step on all drone recordings (no ground truth).

Configurations per recording and direction (10 Hz input, every third frame; Savitzky-Golay kinematics):

=====  ===========================================================================================
L1     nearest lane centre with fixed widths from the aligned right road edge: 3.75 m (``L1_375``)
       and the median spacing of the GMM lane centres of the same recording (``L1_gmm``)
L2     per-point GMM labels of Step 4 (rolling geometry), no temporal consistency
L3     L2 + HGV offset correction (``perspective.correction = "class_offset_empirical"``)
L4     L3 + heuristic Step 5
L5     L3 + HMM Step 5 (feasibility, EM)
=====  ===========================================================================================

Every method also runs without the offset correction (suffix ``-``: L1-, L2 = L3-, L4-, L5-), which
gives the 2 x 4 table (method x offset). The offset is estimated once per direction (by the L3 run)
and passed to the other corrected runs. Stitching follows ``stitch_choice.json`` per campaign.

Metrics (rows more than ``lane_change.edge_buffer_m`` = 30 m from both ends): in-lane overtakings
(central metric; total, per 100 vehicle-km, by class pair), lane transitions and flicker per
vehicle-km, conflict rate (overlap + 1 m), lateral residual (mean |pos_lat - lane centre| of clean
rows; lane centre = median per lane and 10 m bin of the same labelling), traffic state (share of rows
below 60 km/h).

Writes ``<out>/results/method_runs.csv`` (one row per recording, direction, method) and
``method_overtakings.parquet`` (events with time and 60 s block, for a bootstrap over blocks).
"""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import RESULTS, config_from
from recordings import load_recording, recordings, site_dict

EDGE_M = 30.0
BLOCK_S = 60.0
METHODS = {
    "gmm": ({"lane_change": {"enabled": False}}, "lane"),
    "heuristic": ({"lanes": {"assignment_method": "heuristic"}}, "lane_fixed"),
    "hmm": ({"lanes": {"assignment_method": "hmm"}}, "lane_fixed"),
}
NAMES = {("gmm", False): "L2", ("gmm", True): "L3", ("heuristic", False): "L4-", ("heuristic", True): "L4",
         ("hmm", False): "L5-", ("hmm", True): "L5"}  # fmt: skip


def merge(*dicts) -> dict:
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def base_config(site: str, direction: str, campaign: str) -> dict:
    cfg = merge(site_dict(site, direction), {
        "kinematics": {"method": "savgol"}, "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
    })  # fmt: skip
    path = RESULTS / "stitch_choice.json"
    if path.exists():
        choice = json.loads(path.read_text(encoding="utf-8"))
        if choice["enable_stitching"].get(campaign, False):
            cfg = merge(cfg, {"stitching": {"enabled": True, "stages": choice["stages"]}})
    return cfg


def clean_mask(df: pd.DataFrame, label: str) -> pd.Series:
    """Valid main-lane label, not changing lane, not in a lateral excursion (flags only if present)."""
    ok = df[label] >= 1
    for flag in ("is_changing_lane", "is_lateral_excursion"):
        if flag in df.columns:
            ok &= ~df[flag].fillna(False).astype(bool)
    return ok


def lane_centres(df: pd.DataFrame, label: str) -> pd.DataFrame:
    clean = df[clean_mask(df, label)]
    return clean.assign(bin=(clean["pos_lon"] // 10).astype(int)).groupby(["bin", label])["pos_lat"].median()


def fixed_width_labels(df: pd.DataFrame, n_lanes: int, width: float, first_centre: float = 2.0) -> np.ndarray:
    """L1: nearest centre of ``n_lanes`` lanes of ``width`` m; lane 1 centre at the alignment target (2.0 m)."""
    k = np.rint((df["pos_lat"].to_numpy(dtype=float) - first_centre) / width).astype(int) + 1
    return np.clip(k, 1, n_lanes)


def gmm_spacing(df: pd.DataFrame) -> float:
    cen = lane_centres(df, "lane").unstack()
    return float(np.nanmedian(np.diff(cen.to_numpy(), axis=1))) if cen.shape[1] > 1 else 3.75


def metrics(df: pd.DataFrame, label: str) -> tuple:
    from trajlab.analysis.quality.lane_metrics import (
        conflict_rows,
        consistency_metrics,
        in_lane_overtakings,
    )

    ot = in_lane_overtakings(df, lane_col=label)
    s = ot["summary"]
    cm = consistency_metrics(df, label)
    cen = lane_centres(df, label)
    clean = df[clean_mask(df, label)]
    key = pd.MultiIndex.from_arrays([(clean["pos_lon"] // 10).astype(int), clean[label]])
    resid = np.abs(clean["pos_lat"].to_numpy() - cen.reindex(key).to_numpy())
    row = {"overtakings": s["events"], "overtakings_per_100_vkm": s["per_100_vehicle_km"],
           "overtakings_car_hgv": s.get("events_car-hgv", 0), "overtakings_car_car": s.get("events_car-car", 0),
           "overtakings_hgv_hgv": s.get("events_hgv-hgv", 0), "transitions_per_vkm": cm["transitions_per_vehicle_km"],
           "flicker_per_vkm": cm["flicker_per_vehicle_km"], "conflict_rate_1m": float(conflict_rows(df, label, margin_m=1.0).mean()),  # noqa: E501
           "lateral_residual_m": float(np.nanmean(resid)), "vehicle_km": cm["vehicle_km"]}  # fmt: skip
    return row, ot["events"]


def blocks(df: pd.DataFrame, t0: pd.Timestamp) -> pd.Series:
    """Vehicle-km per 60 s block (for rate CIs)."""
    b = ((df["datum"] - t0).dt.total_seconds() // BLOCK_S).astype(int)
    dist = df.groupby("id")["pos_lon"].diff().abs().fillna(0.0)
    return (dist.groupby(b).sum() / 1000.0).rename("vehicle_km")


def method_name(method: str, corrected: bool, gmm_model: str) -> str:
    """L2/L3/L4/L5 (``-`` = without offset correction); suffix ``r`` for the restricted GMM (Chen & Krumm)."""
    name = NAMES[(method, corrected)]
    if gmm_model == "restricted":
        name = name.replace("-", "") + "r" + ("" if corrected or method == "gmm" else "-")
    return name


def run(args) -> tuple:
    key, info, gmm_models, methods = args
    warnings.filterwarnings("ignore")
    import trajlab

    raw = load_recording(key)
    refs = trajlab.estimate_ref_lines(raw)
    t0 = raw["datum"].min()
    rows, events, vkm_blocks = [], [], []
    for sign, ref in zip((1, -1), refs):
        if ref is None:
            continue
        direction = "pos" if sign > 0 else "neg"
        sub = raw[raw["orientation"] == sign]
        base = base_config(info["site"], direction, info["campaign"])
        n_lanes = base.get("lanes", {}).get("n_main_lanes", info["n_main_lanes"])
        offset = None
        outs = {}
        for gmm_model in gmm_models:
            for corrected in (True, False):  # the first corrected run estimates the offset
                for method in methods:
                    extra, label = METHODS[method]
                    persp = {"perspective": {"correction": "none"}}
                    if corrected:
                        persp = {
                            "perspective": {
                                "correction": "class_offset_empirical",
                                **({"offset_m": offset} if offset else {}),
                            }
                        }  # noqa: E501
                    cfg = config_from(merge(base, extra, persp, {"lanes": {"gmm_model": gmm_model}}))
                    out = trajlab.run_pipeline(sub, ref, cfg)
                    meta = trajlab.run_metadata(out)
                    if corrected and offset is None:
                        offset = (meta.get("perspective") or {}).get("offset_m") or None
                    length = float(out["pos_lon"].max())
                    out = out[(out["pos_lon"] > EDGE_M) & (out["pos_lon"] < length - EDGE_M)]
                    outs[(gmm_model, method, corrected)] = (out, label, meta.get("lane_geometry") or {})
        for (gmm_model, method, corrected), (out, label, geo) in outs.items():
            variants = [(method_name(method, corrected, gmm_model), out, label)]
            if method == "gmm" and gmm_model == gmm_models[0]:
                for tag, width in (("L1_375", 3.75), ("L1_gmm", gmm_spacing(out))):
                    lab = out.assign(lane_l1=fixed_width_labels(out, n_lanes, width))
                    variants.append((tag + ("" if corrected else "-"), lab, "lane_l1"))
            sd = list((geo.get("centre_sd_m") or {}).values())
            geo_cols = {"gmm_model": gmm_model, "windows_lane_lost_share": geo.get("windows_lane_lost_share"),
                        "centre_sd_mean_m": float(np.mean(sd)) if sd else np.nan,
                        "centre_sd_max_m": float(np.max(sd)) if sd else np.nan,
                        "n_lanes_found": len(sd)}  # fmt: skip
            for name, df, lab in variants:
                row, ev = metrics(df, lab)
                rows.append({"recording": key, "site": info["site"], "campaign": info["campaign"],
                             "direction": direction, "method": name, "offset_corrected": corrected,
                             "hgv_offset_m": (offset or {}).get("hgv"), **geo_cols,
                             "share_below_60kmh": float((df["speed"] < 60).mean()), **row})  # fmt: skip  # noqa: E501
                if len(ev):
                    ev = ev.assign(recording=key, direction=direction, method=name,
                                   block=((pd.to_datetime(ev["time"]) - t0).dt.total_seconds() // BLOCK_S).astype(int))  # fmt: skip  # noqa: E501
                    events.append(ev)
        first = next(((o, lbl) for (g, m, c), (o, lbl, _) in outs.items() if c), None)
        if first is not None:
            vkm_blocks.append(blocks(first[0], t0).reset_index().assign(recording=key, direction=direction))
    print(key, "done", flush=True)
    return rows, events, vkm_blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=11)
    parser.add_argument("--only", nargs="*", help="recording keys (default: all)")
    parser.add_argument("--gmm-models", nargs="+", default=["free"], choices=["free", "restricted"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--tag", default="", help="output suffix (e.g. _test)")
    args = parser.parse_args()
    recs = recordings()
    keys = args.only or list(recs)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        res = list(pool.map(run, [(k, recs[k], args.gmm_models, args.methods) for k in keys]))
    tag = f"_{args.tag}" if args.tag else ""
    runs = pd.DataFrame([r for rows, _, _ in res for r in rows])
    runs.to_csv(RESULTS / f"method_runs{tag}.csv", index=False)
    ev = [e for _, evs, _ in res for e in evs]
    if ev:
        pd.concat(ev, ignore_index=True).to_parquet(RESULTS / f"method_overtakings{tag}.parquet")
    pd.concat([b for _, _, bs in res for b in bs], ignore_index=True).to_csv(
        RESULTS / f"method_blocks{tag}.csv", index=False
    )  # noqa: E501
    cols = ["overtakings", "windows_lane_lost_share", "centre_sd_mean_m", "transitions_per_vkm", "flicker_per_vkm"]
    print(runs.groupby("method")[cols].mean())


if __name__ == "__main__":
    main()
