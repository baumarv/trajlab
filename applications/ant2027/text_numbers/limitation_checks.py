# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Targeted checks of conspicuous recordings (diagnostic figures and numbers).

1. site1b_r04 dir1: robust in-lane overtakings by view, s and lane; HGV band offset within the views; 10 event pairs.
2. site1b_r05 dir1: error type of the heuristic Step 5 (conflict resolution in standing queues); example.
3. site1b_r06 dir1: HGV share near a car lane centre by speed (< 20 / >= 20 km/h), view and minute.
4. site2_r03 dir1: lane centres over s (joint bend, exclusion zone 940-1040 m); scan of all 44 directions.
5. |a| > 8 m/s² in the paper chain before and after the M&P grid fix (interpolation instead of binning when a
   recording has at most one sample per 10 Hz bin); site2_r08 dir1 example.
   Development check, not part of the reproduction (``--only 5``): it needs the archived caches from before the fix,
   ``<cache>/p9_view_p12`` and ``p9_view_d61``, which the current code cannot rebuild.
6. (dropped: car-following accelerations per campaign; the paper compares no accelerations)
7. Net time-gap contrast (car behind HGV minus car-car) pooled per site with a bootstrap CI over vehicles; per
   recording with case numbers.

Checks 1-4 use the cache of ``assignment_runs.py`` (chain of ``method_compare.py``, per-view offset), 5-7 the paper chain (``<cache>/p9_view``; before the
fix: ``<cache>/p9_view_p12``). Writes ``<out>/figures/internal/limitation_checks/*.png`` and
``<out>/results/limitation_checks.md`` (numbers only).
"""

# ruff: noqa: E501  (report strings and tables)
import json
import os
import sys

import numpy as np
import pandas as pd

from common import CACHE_ROOT, FIGURES, RESULTS, to_markdown

sys.path.insert(0, os.path.dirname(__file__))
from direction_measures import CACHE as RUNS, HGV, centres_from_cars  # noqa: E402

OUT = FIGURES / "internal" / "limitation_checks"
VIEW = CACHE_ROOT / "p9_view"
VIEW_OLD = CACHE_ROOT / "p9_view_p12"
VIEW_D61 = CACHE_ROOT / "p9_view_d61"  # after the grid fix, before the track-end cut
MM = 1 / 25.4


def load_p10(tag: str, setting="view"):
    m = json.loads((RUNS / f"{tag}_meta.json").read_text(encoding="utf-8"))
    vm_path = RUNS / f"{tag}_view_meta.json"
    vm = json.loads(vm_path.read_text(encoding="utf-8")) if vm_path.exists() else {}
    df = pd.read_parquet(RUNS / f"{tag}_{setting}.parquet")
    ev = pd.read_parquet(RUNS / f"{tag}_{setting}_events.parquet")
    df = (
        df[(df["pos_lon"] > 30) & (df["pos_lon"] < m["length_m"] - 30)]
        .sort_values(["id", "datum"])
        .reset_index(drop=True)
    )
    return df, ev, m, vm


def robust(tag, df, ev, col):
    from trajlab.analysis.quality.lane_metrics import robust_in_lane_overtakings

    m = json.loads((RUNS / f"{tag}_meta.json").read_text(encoding="utf-8"))
    sw = pd.read_parquet(RUNS / "swaps.parquet")
    sw = sw[(sw["recording"] == m["recording"]) & (sw["direction"] == m["direction"]) & (sw["setting"] == "view")]
    lc = ev[ev["event_type"] == "lane_change"] if len(ev) else ev
    r = robust_in_lane_overtakings(sw, df, lane_col=col, lane_changes=lc)
    return r[r["status"] == "in_lane"].copy()


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "figure.dpi": 150})
    OUT.mkdir(parents=True, exist_ok=True)
    return plt


# ---------------------------------------------------------------------------------------------------- check 1
def check1(plt, lines):
    import exclusions

    tag = "site1b_r04_pos"
    df, ev, m, vm = load_p10(tag)
    off = exclusions.off_lane_ids(df, "lane_L2")
    b = [-1e9] + vm["view_boundaries_m"] + [1e9]
    rows = []
    for col in ("lane_L5", "lane_L4"):
        r = robust(tag, df, ev, col)
        r["view"] = pd.cut(r["pos_lon"], b, labels=False)
        r["type"] = np.where(r["lat_dist_max"] >= 1.5, "assignment", "position")
        r["off_lane_vehicle"] = r["id_ahead"].isin(off) | r["id_behind"].isin(off)
        t = r.groupby(["view", "lane_before", "type", "off_lane_vehicle"]).size().rename("events").reset_index()
        rows.append(t.assign(method={"lane_L5": "HMM", "lane_L4": "heuristic"}[col]))
        if col == "lane_L5":
            r5 = r
    t = pd.concat(rows)
    # offset variation within a view: HGV band minus the chosen view offset, per 50 m bin
    bp = vm["band_profile"]
    prof = pd.DataFrame({k: v for k, v in bp.items() if isinstance(v, list) and len(v) == len(bp["centre_m"])})
    pairs = r5.sort_values("time").head(10)
    pairs_tab = pairs[
        [
            "time",
            "pos_lon",
            "view",
            "id_ahead",
            "class_ahead",
            "id_behind",
            "class_behind",
            "lat_dist_max",
            "lane_before",
            "off_lane_vehicle",
        ]
    ]
    sh = df[df["id"].isin(off)].groupby("id").agg(cls=("class", "first"), lat_median=("pos_lat", "median"), v_median_kmh=("speed", "median"),
                                                 s_from=("pos_lon", "min"), s_to=("pos_lon", "max"), t_from=("datum", "min"), t_to=("datum", "max"))  # fmt: skip
    cen = df[(df["class"] == "Car")].groupby("lane_L2")["pos_lat"].median()
    lines += ["## 1 site1b_r04 dir1", "", f"Views: boundaries {vm['view_boundaries_m']} m, offsets {np.round(vm['offset_view_m'], 2).tolist()} m. "
              f"Car lane centres (median): {cen.round(2).to_dict()}.", "",
              "Robust in-lane overtakings by view, common lane, error type (assignment: lateral distance >= 1.5 m) and involvement of an "
              "off-lane vehicle (off-lane rule of the exclusions):", "", to_markdown(t.set_index(["method", "view", "lane_before", "type", "off_lane_vehicle"]), "{:.3g}"), "",
              "Off-lane vehicles (median lateral position beyond the outer lane centre + 1.875 m):", "", to_markdown(sh, "{:.3g}"), "",
              "First 10 event pairs (HMM):", "", to_markdown(pairs_tab.set_index("time"), "{:.3g}"), ""]  # fmt: skip
    fig, ax = plt.subplots(1, 3, figsize=(180 * MM, 55 * MM))
    for v, g in r5.groupby("view"):
        ax[0].hist(g["pos_lon"], bins=np.arange(0, 1800, 50), alpha=0.7, label=f"view {v}")
    for x in vm["view_boundaries_m"]:
        ax[0].axvline(x, color="k", lw=0.6, ls=":")
    ax[0].set(xlabel="s [m]", ylabel="robust in-lane overtakings (HMM)")
    ax[0].legend(frameon=False)
    smp = df.sample(min(len(df), 60000), random_state=0)
    ax[1].scatter(smp["pos_lon"], smp["pos_lat"], s=0.2, c="0.7", rasterized=True)
    for vid, g in df[df["id"].isin(off)].groupby("id"):
        ax[1].plot(
            g["pos_lon"], g["pos_lat"], lw=0.8, label=f"id {vid} ({g['class'].iloc[0]}, {g['speed'].median():.0f} km/h)"
        )
    for c in cen:
        ax[1].axhline(c, color="k", lw=0.4, ls="--")
    ax[1].set(xlabel="s [m]", ylabel="d [m]", title="off-lane vehicles vs. car lane centres")
    ax[1].legend(frameon=False, fontsize=5)
    if "hgv_band_m" in prof and "centre_m" in prof:
        ax[2].plot(prof["centre_m"], prof["hgv_band_m"], ".-", lw=0.6, ms=2, label="HGV band − car centre")
    num = [c for c in prof.columns if c != "centre_m"]
    for c in num[:3]:
        ax[2].plot(prof["centre_m"], prof[c], lw=0.6, label=c)
    for x in vm["view_boundaries_m"]:
        ax[2].axvline(x, color="k", lw=0.6, ls=":")
    ax[2].set(xlabel="s [m]", ylabel="[m]", title="HGV band profile (view meta)")
    ax[2].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    fig.savefig(OUT / "check1_site1b_r04_dir1.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- check 2
def check2(plt, lines):
    tag = "site1b_r05_pos"
    df, ev, m, vm = load_p10(tag)
    df["length"] = df["length"].fillna(4.5)
    r4, r5 = robust(tag, df, ev, "lane_L4"), robust(tag, df, ev, "lane_L5")
    moved = df[(df["lane_L4"] != df["lane_L4nc"]) & df["lane_L4nc"].notna()]
    x = df[["id", "datum", "pos_lon", "pos_lat", "length", "lane_L4nc", "class", "speed"]]
    j = moved[["id", "datum", "pos_lon", "pos_lat", "length", "lane_L4nc", "speed", "class"]].merge(
        x, on=["datum", "lane_L4nc"], suffixes=("", "_p")
    )
    j = j[j["id"] != j["id_p"]]
    j["gap"] = (j["pos_lon"] - j["pos_lon_p"]).abs() - (j["length"] + j["length_p"]) / 2
    j = j.sort_values("gap").drop_duplicates(["id", "datum"])
    # standstill net gaps by pair and view
    b = [-1e9] + vm["view_boundaries_m"] + [1e9]
    a = df[df["speed"] < 3].sort_values(["datum", "lane_L4nc", "pos_lon"])
    p = a.shift()
    same = a["datum"].eq(p["datum"]) & a["lane_L4nc"].eq(p["lane_L4nc"]) & ((a["pos_lat"] - p["pos_lat"]).abs() < 1.5)
    grp = lambda c: np.where(c.isin(HGV), "HGV", np.where(c.eq("Car"), "car", "other"))  # noqa: E731
    q = pd.DataFrame({"view": pd.cut(a["pos_lon"], b, labels=False), "leader": grp(a["class"]), "follower": grp(p["class"]),
                      "gap": (a["pos_lon"] - p["pos_lon"]) - (a["length"] + p["length"]) / 2})[same]  # fmt: skip
    q = q[q["leader"].isin(["car", "HGV"]) & q["follower"].isin(["car", "HGV"])]
    qt = q.groupby(["view", "follower", "leader"])["gap"].agg(["median", "size"])
    lines += ["## 2 site1b_r05 dir1", "",
              f"Robust in-lane overtakings: heuristic {len(r4)} (assignment errors {(r4['lat_dist_max'] >= 1.5).sum()}), HMM {len(r5)}. "
              f"Heuristic events by common lane: {r4['lane_before'].value_counts().to_dict()}; by s: "
              f"{pd.cut(r4['pos_lon'], [0, 500, 1000, 1500, 2000]).value_counts().sort_index().to_dict()}.", "",
              f"Samples re-assigned by the conflict resolution (heuristic, L4 != L4nc): {len(moved)} of {moved['id'].nunique()} vehicles; "
              f"median speed {moved['speed'].median():.1f} km/h; net gap to the nearest vehicle with the same pre-resolution label: "
              f"median {j['gap'].median():.2f} m, share overlapping (gap < 0) {(j['gap'] < 0).mean():.2f}; lateral offset to it median "
              f"{(j['pos_lat'] - j['pos_lat_p']).abs().median():.2f} m.", "",
              "Net gap in standing queues (v < 3 km/h, adjacent vehicles with the same pre-resolution label, |Δd| < 1.5 m) by view "
              "and pair (class lengths: car 4.5 m, HGV 12 m):", "", to_markdown(qt, "{:.3g}"), ""]  # fmt: skip
    # example vehicle
    vid = r4[["id_ahead", "id_behind"]].stack().value_counts().index[0]
    g = df[df["id"] == vid]
    t = (g["datum"] - g["datum"].min()).dt.total_seconds()
    fig, ax = plt.subplots(1, 3, figsize=(180 * MM, 55 * MM))
    ax[0].plot(t, g["pos_lat"], "k", lw=0.6, label="d")
    for c, ls in (("lane_L4nc", "-"), ("lane_L4", "--"), ("lane_L5", ":")):
        ax[0].plot(t, g[c] * 3.75 - 1.0, ls=ls, lw=1.0, label=f"{c} (×3.75 − 1)")
    ax[0].set(
        xlabel="t [s]", ylabel="d [m] / label", title=f"id {vid} ({g['class'].iloc[0]}, {g['speed'].median():.0f} km/h)"
    )
    ax[0].legend(frameon=False, fontsize=5)
    jj = j[j["id"] == vid]
    ax[1].plot((jj["datum"] - g["datum"].min()).dt.total_seconds(), jj["gap"], ".", ms=1)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set(xlabel="t [s]", ylabel="net gap to same-lane vehicle [m]", title="re-assigned samples")
    for (f_, l_), gg in q.groupby(["follower", "leader"]):
        ax[2].hist(gg["gap"], bins=np.arange(-15, 30, 1), histtype="step", density=True, label=f"{f_} behind {l_}")
    ax[2].axvline(0, color="k", lw=0.5)
    ax[2].set(xlabel="net gap in standing queue [m]", ylabel="density")
    ax[2].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    fig.savefig(OUT / "check2_site1b_r05_dir1.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- check 3
def check3(plt, lines):
    rows, minute = [], None
    for path in sorted(RUNS.glob("site1b_r*_view.parquet")):
        tag = path.name[: -len("_view.parquet")]
        df, _, m, vm = load_p10(tag)
        cen = centres_from_cars(df, "lane_L2")
        cc = cen.unstack().reindex((df["pos_lon"] // 10).astype(int)).to_numpy()
        near = np.nanmin(np.abs(df["pos_lat"].to_numpy()[:, None] - cc), axis=1)
        h = df["class"].isin(HGV).to_numpy() & np.isfinite(near)
        b = [-1e9] + (vm.get("view_boundaries_m") or []) + [1e9]
        t = pd.DataFrame({"view": pd.cut(df["pos_lon"], b, labels=False), "speed": np.where(df["speed"] < 20, "< 20", ">= 20"),
                          "ok": near <= 0.5})[h]  # fmt: skip
        for (v, s), g in t.groupby(["view", "speed"]):
            rows.append({"direction": tag, "view": v, "speed": s, "n": len(g), "within_0.5_%": 100 * g["ok"].mean()})
        for s, g in t.groupby("speed"):
            rows.append(
                {"direction": tag, "view": "all", "speed": s, "n": len(g), "within_0.5_%": 100 * g["ok"].mean()}
            )
        if tag == "site1b_r06_pos":
            c1 = cen.unstack()[1].reindex((df["pos_lon"] // 10).astype(int)).to_numpy()
            df["r"] = df["pos_lat"] - c1
            hh = df[df["class"].isin(HGV) & (df["pos_lon"] > 600)].copy()
            hh["minute"] = ((hh["datum"] - df["datum"].min()).dt.total_seconds() // 60).astype(int)
            minute = hh.groupby("minute").agg(n=("r", "size"), median_m=("r", "median"), q25=("r", lambda x: x.quantile(0.25)),
                                              q75=("r", lambda x: x.quantile(0.75)), v_kmh=("speed", "median"),
                                              lane2_share=("lane_L2", lambda x: (x == 2).mean()))  # fmt: skip
            sd = df[df["pos_lon"] > 600].groupby("id").agg(cls=("class", "first"), sd=("r", "std"))
            sd_h, sd_c = sd.loc[sd["cls"].isin(HGV), "sd"].median(), sd.loc[sd["cls"] == "Car", "sd"].median()
            offs = [
                (
                    v["view"],
                    round(v["chosen_delta"], 2),
                    round([c for c in v["candidates"] if c["delta"] == v["chosen_delta"]][0]["lane1_share"], 2),
                )
                for v in vm["views"]
            ]
    x = pd.DataFrame(rows)
    piv = x[x["view"] == "all"].pivot(index="direction", columns="speed", values=["n", "within_0.5_%"])
    lines += ["## 3 site1b_r06 dir1", "", "HGV samples within ±0.5 m of a car lane centre, by speed, all directions of campaign 1b:", "",
              to_markdown(piv, "{:.3g}"), "", "site1b_r06 dir1 by view and speed:", "",
              to_markdown(x[x["direction"] == "site1b_r06_pos"].set_index(["view", "speed"]).drop(columns="direction"), "{:.3g}"), "",
              f"View readings (view, offset, lane-1 share of HGVs): {offs}. Median within-track standard deviation of d − lane-1 "
              f"centre (s > 600 m): HGVs {sd_h:.2f} m, cars {sd_c:.2f} m.", "",
              "HGV d − lane-1 car centre per minute (s > 600 m):", "", to_markdown(minute, "{:.3g}"), ""]  # fmt: skip
    fig, ax = plt.subplots(1, 2, figsize=(160 * MM, 55 * MM))
    ax[0].fill_between(minute.index, minute["q25"], minute["q75"], color="C1", alpha=0.3, label="IQR")
    ax[0].plot(minute.index, minute["median_m"], "C1", label="median")
    ax2 = ax[0].twinx()
    ax2.plot(minute.index, minute["v_kmh"], "k:", lw=0.8, label="speed")
    ax2.set_ylabel("median HGV speed [km/h]")
    ax[0].axhline(0, color="k", lw=0.4)
    ax[0].set(xlabel="minute", ylabel="HGV d − lane-1 car centre [m]", title="site1b_r06 dir1, s > 600 m")
    ax[0].legend(frameon=False, fontsize=5, loc="upper left")
    xx = x[(x["view"] == "all")]
    for i, s in enumerate(("< 20", ">= 20")):
        g = xx[xx["speed"] == s]
        ax[1].bar(np.arange(len(g)) + 0.4 * i, g["within_0.5_%"], width=0.4, label=f"{s} km/h")
        ax[1].set_xticks(np.arange(len(g)) + 0.2, g["direction"], rotation=60)
    ax[1].set(ylabel="HGV within ±0.5 m of a car centre [%]")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "check3_site1b_r06_dir1.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- check 4
def lane_centre_profile(tag):
    m = json.loads((RUNS / f"{tag}_meta.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(
        RUNS / f"{tag}_view.parquet", columns=["class", "pos_lon", "pos_lat", "lane_L2", "is_changing_lane"]
    )
    c = df[(df["class"] == "Car") & (df["lane_L2"] >= 1) & ~df["is_changing_lane"].fillna(False).astype(bool)
           & (df["pos_lon"] > 30) & (df["pos_lon"] < m["length_m"] - 30)]  # fmt: skip
    c = c.assign(bin=(c["pos_lon"] // 50).astype(int))
    cen = c.groupby(["bin", "lane_L2"])["pos_lat"].agg(["median", "size"])
    return cen[cen["size"] >= 50]["median"].unstack()


def check4(plt, lines):
    rows = []
    for path in sorted(RUNS.glob("*_view.parquet")):
        tag = path.name[: -len("_view.parquet")]
        cen = lane_centre_profile(tag)
        res = cen - cen.rolling(7, center=True, min_periods=4).median()
        lanes = [la for la in cen.columns if cen[la].notna().sum() > 5]
        r = res[lanes]
        same = (r.notna().sum(axis=1) >= 2) & (np.sign(r).abs().sum(axis=1) == np.sign(r).sum(axis=1).abs())
        mag = r.abs().min(axis=1)
        for b, row in r[same & (mag >= 0.4)].iterrows():
            rows.append({"direction": tag, "s_from_m": b * 50, "s_to_m": b * 50 + 50, "min_abs_dev_m": mag[b],
                         **{f"dev_lane{int(la)}_m": v for la, v in row.items()}})  # fmt: skip
    cand = pd.DataFrame(rows)
    lines += ["## 4 Joint bends of the car lane centres (all 44 directions)", "",
              "Car lane centres (point-wise labels, no lane change) per 50 m bin minus a rolling median over 350 m; candidate: all "
              "lanes deviate in the same direction by >= 0.4 m. Candidates are listed, not excluded; only site2_r03 dir1 940–1040 m is "
              "a configured exclusion zone.", "", to_markdown(cand.set_index(["direction", "s_from_m"]), "{:.3g}"), ""]  # fmt: skip
    cen = lane_centre_profile("site2_r03_pos")
    fig, ax = plt.subplots(figsize=(90 * MM, 55 * MM))
    for la in cen.columns:
        ax.plot(cen.index * 50 + 25, cen[la], ".-", ms=2, lw=0.6, label=f"lane {la}")
    ax.axvspan(940, 1040, color="0.85", label="exclusion zone")
    ax.set(xlabel="s [m]", ylabel="car lane centre d [m]", title="site2_r03 dir1")
    ax.legend(frameon=False, fontsize=5)
    fig.tight_layout()
    fig.savefig(OUT / "check4_site2_r03_dir1.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- check 5
def abs8(src):
    rows = []
    for path in sorted(src.glob("*_out.parquet")):
        tag = path.name[: -len("_out.parquet")]
        m = json.loads((src / f"{tag}_meta.json").read_text(encoding="utf-8"))
        o = pd.read_parquet(path, columns=["id", "datum", "class", "pos_lon", "speed", "acceleration"])
        t0, t1 = o.groupby("id")["datum"].transform("min"), o.groupby("id")["datum"].transform("max")
        o["to_start"], o["to_end"] = (o["datum"] - t0).dt.total_seconds(), (t1 - o["datum"]).dt.total_seconds()
        o = o[(o["pos_lon"] > 30) & (o["pos_lon"] < m["length_m"] - 30)]
        b = o[o["acceleration"].abs() > 8].assign(direction=tag, n_dir=len(o))
        rows.append(b)
    x = pd.concat(rows, ignore_index=True)
    x["campaign"] = x["direction"].str.rsplit("_", n=2).str[0]
    x["where"] = np.select(
        [x["to_start"] <= 1, x["to_end"] <= 1], ["first 1 s of track", "last 1 s of track"], "interior"
    )
    return x


def trim_counts():
    rows = {}
    for path in sorted(VIEW.glob("*_meta.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        c = (m.get("mp_counters") or {}).get("trim_track_ends") or {}
        r = rows.setdefault(m["campaign"], {"rows_removed": 0, "ends_cut": 0, "tracks_removed": 0, "vehicles": 0})
        for k in ("rows_removed", "ends_cut", "tracks_removed"):
            r[k] += c.get(k, 0)
        r["vehicles"] += (m.get("mp_counters") or {}).get("vehicles", 0)
    return pd.DataFrame(rows).T


def check5(plt, lines):
    before, mid, after = abs8(VIEW_OLD), abs8(VIEW_D61), abs8(VIEW)
    tab = pd.concat(
        [
            before.assign(chain="1 before the fixes"),
            mid.assign(chain="2 grid fix"),
            after.assign(chain="3 grid fix + end cut"),
        ]
    )
    t = (
        tab.groupby(["chain", "campaign", "where"])
        .agg(samples=("id", "size"), vehicles=("id", lambda s: s.nunique()))
        .unstack("where")
    )
    cases = after[after["where"] == "interior"].groupby(["direction", "id"]).agg(cls=("class", "first"), n=("acceleration", "size"),
                                                                                a_min=("acceleration", "min"), a_max=("acceleration", "max"),
                                                                                s_from=("pos_lon", "min"), s_to=("pos_lon", "max"), v_kmh=("speed", "median"))  # fmt: skip
    after.groupby(["direction", "id", "where"]).agg(n=("acceleration", "size"), a_min=("acceleration", "min"), a_max=("acceleration", "max"),
                                                    s_from=("pos_lon", "min"), s_to=("pos_lon", "max")).to_csv(RESULTS / "abs_acc_gt8_cases.csv")  # fmt: skip
    lines += ["## 5 |a| > 8 m/s² in the paper chain (inside the 30 m edge filter)", "",
              "1: cache before the fixes; 2: M&P grid fix (positions interpolated onto the 10 Hz grid when a bin holds at most one sample); "
              "3: plus the cut of track ends outside the Step 1 bounds (2 s). All cases of state 3: "
              "`results/abs_acc_gt8_cases.csv`. Track-end cut per campaign (run metadata):", "", to_markdown(t, "{:.4g}"), "",
              to_markdown(trim_counts(), "{:,.0f}"), "",
              "Interior cases after the fix (not within 1 s of a track end):", "", to_markdown(cases, "{:.3g}") if len(cases) else "none", ""]  # fmt: skip
    fig, ax = plt.subplots(1, 2, figsize=(160 * MM, 55 * MM))
    for i, (src, lab) in enumerate(((VIEW_OLD, "before the fixes"), (VIEW, "grid fix + end cut"))):
        o = pd.read_parquet(
            src / "site2_r08_pos_out.parquet", columns=["id", "datum", "pos_lon", "speed", "acceleration"]
        )
        g = o[o["id"] == 328].sort_values("datum")
        t = (g["datum"] - g["datum"].min()).dt.total_seconds()
        ax[0].plot(t, g["acceleration"], lw=0.8, label=lab)
        ax[1].plot(t, g["speed"], lw=0.8, label=lab)
    ax[0].set(xlabel="t [s]", ylabel="a [m/s²]", title="site2_r08 dir1, HGV id 328")
    ax[1].set(xlabel="t [s]", ylabel="v [km/h]")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "check5_site2_r08_dir1.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- checks 6, 7
def check67(plt, lines):
    os.environ["ANT_CHAIN"] = "view"
    from chain_quality import CF, car_following, load_cache

    out, _, _ = load_cache()
    cf = car_following(out, **CF)
    # 6 (car-following accelerations per campaign) is dropped: the paper compares no accelerations
    # 7: time-gap contrast pooled per site, bootstrap over vehicles
    cf["site"] = cf["campaign"].str.split(",").str[0]
    rng = np.random.default_rng(0)
    rows = []
    for (site,), g in cf.groupby(["campaign"]):
        cc_, ch_ = g[g["pair"] == "car-car"], g[g["pair"] == "car behind HGV"]
        vm_cc = cc_.groupby(["recording", "direction", "id"])["gap_s"].median().to_numpy()
        vm_ch = ch_.groupby(["recording", "direction", "id"])["gap_s"].median().to_numpy()
        if len(vm_cc) < 20 or len(vm_ch) < 20:
            continue
        est = np.median(vm_ch) - np.median(vm_cc)
        boot = [
            np.median(rng.choice(vm_ch, len(vm_ch))) - np.median(rng.choice(vm_cc, len(vm_cc))) for _ in range(2000)
        ]
        rows.append({"campaign": site, "vehicles car-car": len(vm_cc), "vehicles car behind HGV": len(vm_ch),
                     "median gap car-car s": np.median(vm_cc), "median gap car behind HGV s": np.median(vm_ch),
                     "contrast s": est, "CI95 low": np.percentile(boot, 2.5), "CI95 high": np.percentile(boot, 97.5)})  # fmt: skip
    t7 = pd.DataFrame(rows).set_index("campaign")
    per = []
    for (camp, rec), g in cf.groupby(["campaign", "recording"]):
        n_cc = g.loc[g["pair"] == "car-car", "id"].nunique()
        n_ch = g.loc[g["pair"] == "car behind HGV", "id"].nunique()
        per.append({"campaign": camp, "recording": rec, "vehicles car-car": n_cc, "vehicles car behind HGV": n_ch,
                    "contrast s (vehicle medians)": (g[g["pair"] == "car behind HGV"].groupby("id")["gap_s"].median().median()
                                                     - g[g["pair"] == "car-car"].groupby("id")["gap_s"].median().median())
                    if n_cc and n_ch else np.nan})  # fmt: skip
    lines += ["## 7 Net time-gap contrast (car behind HGV − car-car), FollowNet criteria, paper chain", "",
              "Per vehicle the median net time gap; contrast of the medians over vehicles; 95 % CI: bootstrap over vehicles "
              "(2000 resamples, seed 0).", "", to_markdown(t7, "{:.3g}"), "",
              "Per recording (both directions; descriptive only, with the number of vehicles):", "",
              to_markdown(pd.DataFrame(per).set_index(["campaign", "recording"]), "{:.3g}"), ""]  # fmt: skip


def main():
    import argparse

    parser = argparse.ArgumentParser()
    # check 5 is a development check (archived caches p9_view_p12 / p9_view_d61 from before the grid fix, see README): --only 5
    parser.add_argument("--only", default="12346", help="checks to run (default 1-4 and 6-7; 5 only on request)")
    args = parser.parse_args()
    plt = setup()
    lines = [
        "# Targeted checks (numbers)",
        "",
        "Figures: `figures/internal/limitation_checks/`.",
        "",
    ]
    for key, fn in (("1", check1), ("2", check2), ("3", check3), ("4", check4), ("5", check5), ("6", check67)):
        if key in args.only:
            fn(plt, lines)
    (RESULTS / "limitation_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode()[:20000])


if __name__ == "__main__":
    main()
