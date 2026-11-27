# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Circularity of the in-lane overtaking indicator, exposure and assignment quality beyond overtakings, from the cache
of ``assignment_runs.py``.

Per direction and correction setting (rows more than 30 m from both ends):

* **standard** in-lane overtakings (``in_lane_overtakings``, as in ``method_compare.py``) per level;
* **robust** in-lane overtakings (``order_swaps`` + ``robust_in_lane_overtakings``: same lane 2 s before
  and 2 s after the swap episode, lane changes of the heuristic detector exempt);
* **lateral cross-check**: swaps whose lateral distance stays below 1.5 m during the episode (label-free);
* **exposure**: all swaps with a lateral distance below 1.5 lane widths (5.6 m) at the crossing;
* **conflict-resolution episodes** (with correction): runs where the label with resolution differs from
  the label without; duration, share < 2 s, track-end snapping, overlap with a swap of the vehicle;
* **assignment quality**: lane changes per vkm and share without lateral movement (|d(t+3 s) - d(t-3 s)| < 1.5 m);
  unexplained leader changes per vkm (leaders recomputed from each label set) and share of
  car-following segments (|dv| < 2 m/s, gap < 100 m, >= 5 s) containing one; off-centre samples
  (|d - centre| > 1.0 / 1.5 m outside detector windows; centres from cars only); agreement heuristic
  vs. HMM.

Writes ``<out>/results/in_lane_overtaking.md`` and the raw tables ``direction_metrics.csv``, ``cr_episodes.csv``,
``robust_events.parquet``, ``overtaking_blocks.csv``.
"""

# ruff: noqa: E501  (report strings and tables)
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CACHE_ROOT, RESULTS, to_markdown  # noqa: E402
from assignment_runs import CACHE  # noqa: E402
from recordings import CAMPAIGN_LABELS  # noqa: E402

# ANT_EXCLUDE=1 applies inputs/paper_exclusions.json (zones, off-lane vehicles) after the
# edge filter and writes every output with the suffix "_excl"
EXCLUDE = os.environ.get("ANT_EXCLUDE", "") == "1"
# ANT_HMM_VARIANTS=1 adds the HMM variants V1 (no conflict resolution) and V2 (damped) from <cache>/p16/ours
# (settings nocorr and view; V3 = V2 on our data) and writes every output with the extra suffix "_hmm"
HMM_VARIANTS = os.environ.get("ANT_HMM_VARIANTS", "") == "1"
HMM_CACHE = CACHE_ROOT / "p16" / "ours"
# Width sensitivity: ANT_L1_WIDTH=3.5 relabels the fixed-width method L1 with that lane width (lane-1 centre at the
# alignment target 2.0 m, as assignment_runs) and analyses L1 only; outputs get the extra suffix "_w350"
L1_WIDTH = float(os.environ["ANT_L1_WIDTH"]) if os.environ.get("ANT_L1_WIDTH") else None
OUT = (
    ("_excl" if EXCLUDE else "") + ("_hmm" if HMM_VARIANTS else "") + (f"_w{round(L1_WIDTH * 100)}" if L1_WIDTH else "")
)

EDGE_M = 30.0
LANE_W = 3.75
METHODS = ["L1"] if L1_WIDTH else ["L1", "L2", "L4", "L4nc", "L5", "L5nc"] + (["V1", "V2"] if HMM_VARIANTS else [])
NAMES = {"L1": "fixed lane widths", "L2": "point-wise GMM", "L4": "heuristic", "L4nc": "heuristic, no conflict resolution",
         "L5": "HMM", "L5nc": "HMM, no conflict resolution"}  # fmt: skip
C4_METHODS = ["L1"] if L1_WIDTH else ["L1", "L2", "L4", "L5"] + (["V1", "V2"] if HMM_VARIANTS else [])
CAMPAIGNS = CAMPAIGN_LABELS
HGV = ("Heavy Vehicle", "Truck", "Bus")


def runs_of(mask: np.ndarray) -> list:
    """(start, end exclusive) of True runs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def transitions(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Label changes per vehicle: id, time, from, to, position in the frame."""
    d = df[["id", "datum", col, "pos_lat"]].reset_index(drop=True)
    prev = d.groupby("id")[col].shift()
    ch = prev.notna() & (d[col] != prev) & (d[col] >= 0) & (prev >= 0)
    return d.loc[ch, ["id", "datum"]].assign(frm=prev[ch].to_numpy(), to=d.loc[ch, col].to_numpy())


def lateral_move(df: pd.DataFrame, tr: pd.DataFrame, half_s: float = 3.0) -> np.ndarray:
    """|d(t + half) - d(t - half)| at each transition (nearest samples of the vehicle)."""
    out = np.full(len(tr), np.nan)
    g = {k: v for k, v in df[["id", "datum", "pos_lat"]].groupby("id")}
    h = pd.Timedelta(seconds=half_s)
    for k, (vid, t) in enumerate(zip(tr["id"], tr["datum"])):
        v = g[vid]
        a = v.loc[v["datum"] <= t - h, "pos_lat"]
        b = v.loc[v["datum"] >= t + h, "pos_lat"]
        a = a.iloc[-1] if len(a) else v["pos_lat"].iloc[0]
        b = b.iloc[0] if len(b) else v["pos_lat"].iloc[-1]
        out[k] = abs(b - a)
    return out


def as_instants(tr: pd.DataFrame) -> pd.DataFrame:
    """Label transitions as lane-change intervals of zero length (``time_start = time_end``) and as ``time``."""
    return tr.assign(time_start=tr["datum"], time_end=tr["datum"], time=tr["datum"])


def leader_changes(df: pd.DataFrame, col: str, explain: pd.DataFrame, old_tr: pd.DataFrame, window_s: float = 2.0):
    """Leader changes (leaders recomputed from the labels ``col``) and why each is explained within +-window_s.

    The measure of ``trajlab.analysis.quality.lane_metrics.detect_leader_changes`` (the definition of the paper):
    only **detected** lane changes explain a change (``explain``: detector lane changes, or the label transitions
    *before* the conflict resolution, i.e. the heuristic's crossovers / the HMM's decoded lane changes) — of the
    vehicle itself (``ego``), of the old leader (cut-out, ``old``), of the new leader (cut-in, ``new``) — or the old
    leader leaving the section (``exit``). Conflict-resolution re-assignments do not explain anything.
    ``explained_old``: the earlier, partly circular definition (any label transition of ``old_tr``, i.e. the final
    labels, explains). Returns the changes and the leaders per sample.
    """
    from trajlab.analysis.quality.lane_metrics import compute_leaders, detect_leader_changes

    lead = compute_leaders(df, col)
    changes = detect_leader_changes(
        df, explain, col, leaders=lead, label_changes=as_instants(old_tr), window_s=window_s
    )
    return changes, lead


def cf_segments(df: pd.DataFrame, lead: pd.DataFrame) -> pd.DataFrame:
    """Car-following segments (|dv| < 2 m/s, gap < 100 m, same leader, >= 5 s) with start/end time."""
    d = df[["id", "datum", "pos_lon", "speed", "length"]].merge(lead, on=["id", "datum"], how="left")
    d = d[d["id_front"].notna()].copy()
    ld = df[["id", "datum", "pos_lon", "speed", "length"]].rename(
        columns={"id": "id_front", "pos_lon": "lon_f", "speed": "v_f", "length": "len_f"}
    )
    d["id_front"] = d["id_front"].astype(df["id"].dtype)
    d = d.merge(ld, on=["id_front", "datum"], how="inner").sort_values(["id", "datum"]).reset_index(drop=True)
    gap = d["lon_f"] - d["pos_lon"] - (d["len_f"].fillna(4.5) + d["length"].fillna(4.5)) / 2
    ok = ((d["v_f"] - d["speed"]).abs() / 3.6 < 2.0) & (gap < 100) & (gap > 0) & (d["speed"] > 5)
    brk = (~ok) | (d["id"] != d["id"].shift()) | (d["id_front"] != d["id_front"].shift())
    d["run"] = brk.cumsum()
    d = d[ok]
    seg = d.groupby("run").agg(id=("id", "first"), t0=("datum", "min"), t1=("datum", "max"))
    return seg[(seg["t1"] - seg["t0"]).dt.total_seconds() >= 5.0]


def centres_from_cars(df: pd.DataFrame, col: str) -> pd.Series:
    c = df[(df["class"] == "Car") & (df[col] >= 1)]
    return c.groupby([(c["pos_lon"] // 10).astype(int), c[col]])["pos_lat"].median()


def analyse(path_meta) -> dict:
    warnings.filterwarnings("ignore")
    from trajlab.analysis.quality.lane_metrics import (
        conflict_rows,
        consistency_metrics,
        in_lane_overtakings,
        order_swaps,
        robust_in_lane_overtakings,
    )

    meta = json.loads(open(path_meta, encoding="utf-8").read())
    tag = os.path.basename(path_meta)[: -len("_meta.json")]
    rows, eps, swaps_all, robev, blocks = [], [], [], [], []
    settings = ["corr", "nocorr"] + (["view"] if (CACHE / f"{tag}_view.parquet").exists() else [])
    if HMM_VARIANTS:
        settings = [
            s for s in ("corr", "nocorr", "view") if s in settings and (HMM_CACHE / f"{tag}_{s}.parquet").exists()
        ]
    for setting in settings:
        df = pd.read_parquet(CACHE / f"{tag}_{setting}.parquet")
        if HMM_VARIANTS:
            v = pd.read_parquet(HMM_CACHE / f"{tag}_{setting}.parquet")
            df = df.merge(v, on=["id", "datum"], how="left")
            for c in ("lane_V1", "lane_V2", "lane_V2nc"):
                df[c] = df[c].fillna(-1).astype(int)
        if L1_WIDTH:
            from method_compare import fixed_width_labels

            df["lane_L1"] = fixed_width_labels(df, int(df["lane_L1"].max()), L1_WIDTH)
        ev = pd.read_parquet(CACHE / f"{tag}_{setting}_events.parquet")
        df = (
            df[(df["pos_lon"] > EDGE_M) & (df["pos_lon"] < meta["length_m"] - EDGE_M)]
            .sort_values(["id", "datum"])
            .reset_index(drop=True)
        )
        if EXCLUDE:
            import exclusions

            df = exclusions.apply(df, meta["recording"], meta["direction"], "lane_L2")[0].reset_index(drop=True)
        lc = ev[ev["event_type"] == "lane_change"] if len(ev) else ev
        swaps = order_swaps(df, max_lateral_m=1.5 * LANE_W)
        swaps_all.append(swaps.assign(setting=setting))
        cong = bool((df["speed"] < 60).mean() > 0.1)
        base = {"recording": meta["recording"], "campaign": CAMPAIGNS[meta["campaign"]], "direction": meta["direction"],
                "setting": setting, "congested": cong, "exposure_swaps": int((swaps["lat_dist_cross"] < 1.5 * LANE_W).sum()),
                "lateral_swaps": int((swaps["lat_dist_max"] < 1.5).sum())}  # fmt: skip
        # 60 s blocks (vehicle-km) for the paired bootstrap, HGV/car samples near a car lane centre
        # (centres from the cars' point-wise GMM labels per 10 m bin), HGV lane changes < 4 s
        t_blk0 = df["datum"].min()
        blk = ((df["datum"] - t_blk0).dt.total_seconds() // 60).astype(int)
        dist_lon = df.groupby("id")["pos_lon"].diff().abs().fillna(0.0)
        blocks.append(pd.DataFrame({"block": blk, "vkm": dist_lon / 1000.0}).groupby("block")["vkm"].sum().reset_index()
                      .assign(recording=meta["recording"], direction=meta["direction"], setting=setting))  # fmt: skip
        cen = centres_from_cars(df, "lane_L2")
        cc = cen.unstack().reindex((df["pos_lon"] // 10).astype(int)).to_numpy()
        near = (
            np.nanmin(np.abs(df["pos_lat"].to_numpy()[:, None] - cc), axis=1) if cc.size else np.full(len(df), np.nan)
        )
        for cls, msk in (("car", df["class"].eq("Car").to_numpy()), ("hgv", df["class"].isin(HGV).to_numpy())):
            ok = msk & np.isfinite(near)
            base[f"{cls}_centre_n"] = int(ok.sum())
            base[f"{cls}_within_0_5m"] = int((near[ok] <= 0.5).sum())
        if len(ev) and "class" in ev.columns:
            e_h = ev[(ev["event_type"] == "lane_change") & ev["class"].isin(HGV)]
            if "near_road_end" in e_h:
                e_h = e_h[~e_h["near_road_end"].fillna(False).astype(bool)]
            dur = (pd.to_datetime(e_h["time_end"]) - pd.to_datetime(e_h["time_start"])).dt.total_seconds()
            base["hgv_lc"], base["hgv_lc_below_4s"] = len(e_h), int((dur < 4.0).sum())
        flags = df[["is_changing_lane", "is_lateral_excursion"]]
        for m in METHODS:
            col = f"lane_{m}"
            d = df.drop(columns=["is_changing_lane", "is_lateral_excursion"]) if m in ("L1", "L2") else df
            if m.startswith("L5") or m.startswith("V"):
                d = df.drop(columns=["is_changing_lane", "is_lateral_excursion"])
            std = in_lane_overtakings(d, lane_col=col)["summary"]
            rob = robust_in_lane_overtakings(swaps, df, lane_col=col, lane_changes=lc)
            rin = rob[rob["status"] == "in_lane"]
            if len(rin):
                robev.append(rin[["time", "lat_dist_max", "class_pair"]].assign(
                    recording=meta["recording"], direction=meta["direction"], setting=setting, method=m,
                    block=((rin["time"] - t_blk0).dt.total_seconds() // 60).astype(int)))  # fmt: skip
            cm = consistency_metrics(df, col)
            row = {**base, "method": m, "vehicle_km": std["vehicle_km"], "standard": std["events"],
                   "robust": int((rob["status"] == "in_lane").sum()),
                   "robust_assignment": int((rin["lat_dist_max"] >= 1.5).sum()), "robust_exempt": int((rob["status"] == "exempt_lane_change").sum()),
                   "robust_undetermined": int((rob["status"] == "undetermined").sum()),
                   "transitions_per_vkm": cm["transitions_per_vehicle_km"], "flicker_per_vkm": cm["flicker_per_vehicle_km"],
                   "conflict_rate_1m": float(conflict_rows(df, col, margin_m=1.0).mean())}  # fmt: skip
            if m in C4_METHODS:
                tr = transitions(df, col)
                mv = lateral_move(df, tr) if len(tr) else np.array([])
                row["lc_without_lateral_move"] = float((mv < 1.5).mean()) if len(mv) else np.nan
                if m in ("L4", "L5", "V2"):  # detected lane changes = labels before the conflict resolution
                    explain = as_instants(transitions(df, f"lane_{m}nc"))
                elif m == "V1":  # no conflict resolution: the HMM's own labels are its detected lane changes
                    explain = as_instants(transitions(df, "lane_V1"))
                else:  # no Step 5: lane changes of the detector (heuristic classification)
                    explain = lc
                lcev, lead = leader_changes(df, col, explain, old_tr=tr)
                row["leader_changes"] = len(lcev)
                row["unexplained_leader_changes"] = int((~lcev["explained"]).sum())
                row["unexplained_leader_changes_old_def"] = int((~lcev["explained_old"]).sum())
                for r in ("ego", "old", "new", "exit"):
                    row[f"leader_explained_{r}"] = int((lcev["reason"] == r).sum())
                row["leader_explained_only_by_label_change"] = int((lcev["explained_old"] & ~lcev["explained"]).sum())
                seg = cf_segments(df, lead)
                un = lcev[~lcev["explained"]]
                hit = 0
                if len(seg) and len(un):
                    by = {k: g["datum"].to_numpy() for k, g in un.groupby("id")}
                    for vid, t0, t1 in zip(seg["id"], seg["t0"], seg["t1"]):
                        x = by.get(vid)
                        if x is not None and ((x >= np.datetime64(t0)) & (x <= np.datetime64(t1))).any():
                            hit += 1
                row["cf_segments"] = len(seg)
                row["cf_segments_with_unexplained"] = hit
                cen = centres_from_cars(df, col)
                clean = (
                    (df[col] >= 1)
                    & ~flags["is_changing_lane"].fillna(False).astype(bool)
                    & ~flags["is_lateral_excursion"].fillna(False).astype(bool)
                )
                c = df[clean]
                key = pd.MultiIndex.from_arrays([(c["pos_lon"] // 10).astype(int), c[col]])
                dist = np.abs(c["pos_lat"].to_numpy() - cen.reindex(key).to_numpy())
                hgv = c["class"].isin(HGV).to_numpy()
                for cls, msk in (("car", c["class"].eq("Car").to_numpy()), ("hgv", hgv)):
                    dd = dist[msk & np.isfinite(dist)]
                    row[f"n_samples_{cls}"] = len(dd)
                    row[f"off_1.0_{cls}"] = int((dd > 1.0).sum())
                    row[f"off_1.5_{cls}"] = int((dd > 1.5).sum())
            rows.append(row)
        same = df["lane_L4"] == df["lane_L5"]
        rows.append({**base, "method": "agreement", "samples": len(df), "samples_same": int(same.sum()),
                     "vehicles": int(df["id"].nunique()), "vehicles_same": int(same.groupby(df["id"]).all().sum())})  # fmt: skip
        if setting == "corr":
            for m, mnc in (("L4", "L4nc"), ("L5", "L5nc")):
                for vid, g in df.groupby("id", sort=False):
                    diff = (g[f"lane_{m}"] != g[f"lane_{mnc}"]).to_numpy()
                    if not diff.any():
                        continue
                    t = g["datum"].to_numpy()
                    for s0, s1 in runs_of(diff):
                        eps.append({"recording": meta["recording"], "campaign": CAMPAIGNS[meta["campaign"]], "direction": meta["direction"],
                                    "congested": cong, "method": m, "id": vid, "t0": t[s0], "t1": t[s1 - 1],
                                    "duration_s": (t[s1 - 1] - t[s0]) / np.timedelta64(1, "s") + 0.1,
                                    "track_end": bool(s0 == 0 or s1 == len(g))})  # fmt: skip
            e = pd.DataFrame(eps)
            if len(e) and len(swaps):
                sw = pd.concat([swaps[["id_ahead", "time_start", "time_end"]].rename(columns={"id_ahead": "id"}),
                                swaps[["id_behind", "time_start", "time_end"]].rename(columns={"id_behind": "id"})])  # fmt: skip
                by = {
                    k: (
                        g["time_start"].to_numpy() - np.timedelta64(2, "s"),
                        g["time_end"].to_numpy() + np.timedelta64(2, "s"),
                    )
                    for k, g in sw.groupby("id")
                }
                e["with_swap"] = [
                    bool(((by[v][0] <= t1) & (by[v][1] >= t0)).any()) if v in by else False
                    for v, t0, t1 in zip(e["id"], e["t0"], e["t1"])
                ]
            eps = e.to_dict("records") if len(e) else []
    print(tag, "analysed", flush=True)
    return {
        "rows": rows,
        "episodes": eps,
        "robust_events": pd.concat(robev) if robev else pd.DataFrame(),
        "blocks": pd.concat(blocks),
        "swaps": pd.concat(swaps_all).assign(recording=meta["recording"], direction=meta["direction"]),
    }


def rate(r):
    v = r["vehicle_km"].sum()
    return lambda c: 100 * r[c].sum() / v if v else np.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--reuse", action="store_true", help="aggregate the saved per-direction tables only")
    args = parser.parse_args()
    if not args.reuse:
        metas = sorted(str(p) for p in CACHE.glob("*_meta.json") if not p.name.endswith("_view_meta.json"))
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            res = list(pool.map(analyse, metas))
        pd.DataFrame([r for x in res for r in x["rows"]]).to_csv(RESULTS / f"direction_metrics{OUT}.csv", index=False)
        pd.DataFrame([e for x in res for e in x["episodes"]]).to_csv(RESULTS / f"cr_episodes{OUT}.csv", index=False)
        pd.concat([x["swaps"] for x in res]).to_parquet(CACHE / f"swaps{OUT}.parquet")
        pd.concat([x["robust_events"] for x in res if len(x["robust_events"])]).to_parquet(
            RESULTS / f"robust_events{OUT}.parquet"
        )
        pd.concat([x["blocks"] for x in res]).to_csv(RESULTS / f"overtaking_blocks{OUT}.csv", index=False)
    if not HMM_VARIANTS and not L1_WIDTH:  # report() needs the constant-offset setting
        report()


def report():
    m = pd.read_csv(RESULTS / f"direction_metrics{OUT}.csv")
    eps = pd.read_csv(RESULTS / f"cr_episodes{OUT}.csv")
    lines = ["# In-lane overtaking indicator, exposure, assignment quality", ""]
    lv = m[m["method"].isin(METHODS)]

    def agg(g):
        v = g["vehicle_km"].sum()
        exp = g.drop_duplicates(["recording", "direction"])["exposure_swaps"].sum()
        lat = g.drop_duplicates(["recording", "direction"])["lateral_swaps"].sum()
        return pd.Series({"vkm": v, "standard": g["standard"].sum(), "standard_per_100vkm": 100 * g["standard"].sum() / v,
                          "robust": g["robust"].sum(), "robust_per_100vkm": 100 * g["robust"].sum() / v,
                          "robust_share_of_swaps": g["robust"].sum() / exp if exp else np.nan,
                          "lateral_lt_1.5m_per_100vkm": 100 * lat / v, "exposure_swaps": exp,
                          "transitions_per_vkm": np.average(g["transitions_per_vkm"], weights=g["vehicle_km"]),
                          "flicker_per_vkm": np.average(g["flicker_per_vkm"], weights=g["vehicle_km"]),
                          "conflict_rate_1m": np.average(g["conflict_rate_1m"], weights=g["vehicle_km"])})  # fmt: skip

    corr = lv[lv["setting"] == "corr"]
    t_all = corr.groupby("method").apply(agg).reindex(METHODS)
    t_camp = corr.groupby(["campaign", "method"]).apply(agg)
    t_state = (
        corr.assign(state=np.where(corr["congested"], "congested", "free flow")).groupby(["state", "method"]).apply(agg)
    )
    cols = [
        "standard_per_100vkm",
        "robust_per_100vkm",
        "lateral_lt_1.5m_per_100vkm",
        "robust_share_of_swaps",
        "transitions_per_vkm",
        "flicker_per_vkm",
        "conflict_rate_1m",
    ]
    lines += ["## With correction, all directions", "", to_markdown(t_all[cols + ["standard", "robust", "exposure_swaps", "vkm"]], "{:.3g}"), "",
              "## Per campaign", "", to_markdown(t_camp[cols + ["standard", "robust"]], "{:.3g}"), "",
              "## Free flow vs. congested (> 10 % of rows < 60 km/h)", "", to_markdown(t_state[cols + ["standard", "robust"]], "{:.3g}"), ""]  # fmt: skip
    # conflict-resolution episodes
    if len(eps):
        e = eps.assign(short=eps["duration_s"] < 2.0)
        vkm = corr[corr["method"] == "L4"].groupby("campaign")["vehicle_km"].sum()
        tab = e.groupby(["method", "campaign"]).agg(episodes=("id", "size"), median_s=("duration_s", "median"),
                                                     p90_s=("duration_s", lambda x: np.percentile(x, 90)), share_lt_2s=("short", "mean"),
                                                     track_end=("track_end", "mean"), with_swap=("with_swap", "sum"))  # fmt: skip
        tab["per_vkm"] = tab["episodes"] / tab.index.get_level_values("campaign").map(vkm).to_numpy()
        lines += ["## Conflict-resolution re-assignments (labels with vs. without resolution, with correction)", "",
                  "`track_end`: share of episodes touching the first/last sample of the track (heuristic edge snapping); "
                  "`with_swap`: episodes overlapping (±2 s) an order swap of the vehicle (label-free).", "",
                  to_markdown(tab, "{:.3g}"), ""]  # fmt: skip
    (RESULTS / f"in_lane_overtaking{OUT}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
