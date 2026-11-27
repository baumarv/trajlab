# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Figure 2 of the ANT 2027 paper — quality of the processed dataset (default chain).

Default chain: ``class_offset_empirical``, restricted GMM, heuristic Step 5, stitching of ``stitch_choice.json``, M&P
kinematics (0.5 Hz), 10 Hz global grid; rows within 30 m of either road end and ``near_road_end`` events excluded.

``--refresh`` runs the chain on all directions of the drone recordings and caches per direction (``<cache>/p9``):
the output columns needed here, the lane-change events and the finite-difference accelerations of the
provider positions (projected, before any processing). Without ``--refresh`` everything is drawn from
the cache.

Panels (160 x 50 mm, 8 pt; car blue, HGV orange):

(a) longitudinal acceleration by class (M&P, pooled over all campaigns; provider finite differences as
    a thin grey reference), density on a log axis within ±4 m/s² (share outside reported);
(b) lane-change durations by class, campaigns 1a + 2 (solid) vs. campaign 1b (dashed);
(c) variant c1: ECDF of the net time gap in car following by leader-follower pair; variant c2:
    density of the car-car net time gap over speed (separate file).

Car following (``car_following``): FollowNet criteria (Chen et al. 2023, Scientific Data 10:828) — same
leader for at least 15 s, lateral distance <= 2 m, no low-speed/standstill events — plus a net gap below
100 m (highD car-following studies). Sensitivity: each threshold -50 % / +50 % and a steady-following
variant (|dv| < 1.52 m/s, source to be verified). If the medians move by more than 0.3 s over this range,
the report gives the distribution shape and the class contrast instead of absolute medians.

Writes ``<out>/figures/paper/final/fig2_quality.{pdf,png}``, ``fig2_quality_c2.{pdf,png}``,
optionally ``fig2d_speed_map.{pdf,png}``, and ``<out>/results/fig2_numbers.md``.
"""

# ruff: noqa: E501  (report strings)
import argparse
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CACHE_ROOT, FIGURES, RESULTS, config_from, to_markdown  # noqa: E402
from recordings import CAMPAIGN_LABELS, load_recording, recordings  # noqa: E402

# Chain (env ANT_CHAIN, inherited by the workers): "empirical" (default chain of method_compare) or "view" (HGV offset
# per camera view, the paper chain: the offset changes at the camera hand-overs); the view chain has its own cache
# and file suffix.
CHAIN = os.environ.get("ANT_CHAIN", "empirical")
# ANT_CHAIN_EXCLUDE=1 applies inputs/paper_exclusions.json in load_cache (suffix "_excl")
EXCLUDE = os.environ.get("ANT_CHAIN_EXCLUDE", "") == "1"
SUFFIX = ("_view" if CHAIN == "view" else "") + ("_excl" if EXCLUDE else "")
# paper chain: HMM (fewer robust in-lane overtakings in campaign 1b than the heuristic)
STEP5 = os.environ.get("ANT_CHAIN_STEP5", "hmm" if CHAIN == "view" else "heuristic")
# The paper chain uses V3 (damped conflict resolution, min_aux_zone_m 50: higher lane-change F1 on exiD at the same
# accuracy) and the robust reading; ANT_CHAIN_HMM_V3=0 runs the chain without them
V3 = CHAIN == "view" and os.environ.get("ANT_CHAIN_HMM_V3", "1") == "1"
# paper chain: cut M&P track ends left outside the Step 1 bounds (Step 1 never moves the first / last position)
TRIM_S = 2.0 if CHAIN == "view" else None
CACHE = CACHE_ROOT / ("p9_view" if CHAIN == "view" else "p9")
FINAL = FIGURES / "paper" / "final"
EDGE_M = 30.0
MM = 1 / 25.4
COLORS = {"car": "#1f77b4", "HGV": "#ff7f0e"}
CAMPAIGNS = CAMPAIGN_LABELS
C1B = CAMPAIGN_LABELS["site1b"]  # the congested campaign (HGV lane changes), drawn apart from campaigns 1a and 2
HGV_CLASSES = ("Heavy Vehicle", "Truck", "Bus")
COLS = ["id", "datum", "class", "pos_lon", "pos_lat", "speed", "acceleration", "lane_fixed", "is_changing_lane",
        "is_lateral_excursion", "id_front", "clearance_front", "mp_reconstructed", "length"]  # fmt: skip
HIGHD = RESULTS / "highd_summary.json"  # highD (same code) as gray reference curves in (b) and (c), if present
HIGHD_STYLE = {"color": "0.55", "lw": 0.9}
LC_FILTER_S = 3.0  # minimum lane-change duration for behavioural statistics
CF = {"min_s": 15.0, "max_lat_m": 2.0}  # FollowNet exactly (Chen et al. 2023): same leader >= 15 s, lateral < 2 m


def group(c) -> str:
    return "HGV" if c in HGV_CLASSES else ("car" if c == "Car" else "other")


def default_config(site: str, direction: str, campaign: str):
    from method_compare import base_config, merge

    base = base_config(site, direction, campaign)
    base.pop("kinematics", None)  # default M&P (base_config sets Savitzky-Golay for method_compare)
    base.pop("surroundings", None)  # default: neighbours on (base_config switches them off for method_compare)
    persp = {"correction": "class_offset_empirical_view" if CHAIN == "view" else "class_offset_empirical"}
    if CHAIN == "view" and V3:  # paper chain: robust reading of the per-view offset (changes no view on our data)
        persp["view_robust_reading"] = True
    cfg = merge(base, {"perspective": persp,
                       "lanes": {"gmm_model": "restricted", "assignment_method": STEP5,
                                 **({"hmm": {"conflict_damping": True, "min_aux_zone_m": 50.0}} if V3 and STEP5 == "hmm" else {})},
                       "kinematics": {"mp": {"trim_track_ends_sec": TRIM_S}}})  # fmt: skip
    return config_from(cfg)


def run(args):
    key, info = args
    warnings.filterwarnings("ignore")
    import trajlab
    from distributions import raw_acc_jerk

    raw = load_recording(key)
    refs = trajlab.estimate_ref_lines(raw)
    CACHE.mkdir(parents=True, exist_ok=True)
    for sign, ref in zip((1, -1), refs):
        if ref is None:
            continue
        direction = "pos" if sign > 0 else "neg"
        sub = raw[raw["orientation"] == sign]
        cfg = default_config(info["site"], direction, info["campaign"])
        res = trajlab.run_pipeline_detailed(sub, ref, cfg)
        out, events = res.tracks, res.events
        meta = trajlab.run_metadata(out)
        length = float(out["pos_lon"].max())
        tag = f"{key}_{direction}"
        o = pd.DataFrame(out[[c for c in COLS if c in out.columns]])
        o.attrs = {}
        o.to_parquet(CACHE / f"{tag}_out.parquet")
        ev = pd.DataFrame(events if events is not None else [])
        ev.attrs = {}
        ev.to_parquet(CACHE / f"{tag}_events.parquet")
        proj = pd.DataFrame(trajlab.processing.project_onto_centerline(sub, ref))
        proj = proj[(proj["pos_lon"] > EDGE_M) & (proj["pos_lon"] < length - EDGE_M)]
        rows = []
        for cls, g in proj.groupby(proj["class"].map(group)):
            if cls == "other":
                continue
            a, j = raw_acc_jerk(g)
            rows.append(pd.DataFrame({"group": cls, "acc": a, "jerk": j}))
        pd.concat(rows, ignore_index=True).to_parquet(CACHE / f"{tag}_rawacc.parquet")
        (CACHE / f"{tag}_meta.json").write_text(json.dumps({
            "recording": key, "campaign": info["campaign"], "direction": direction, "length_m": length,
            "perspective": meta.get("perspective"), "lane_geometry_windows": None,
            "mp_counters": meta.get("mp_counters")}, default=str), encoding="utf-8")  # fmt: skip
    print(key, "done", flush=True)


def load_cache() -> tuple:
    outs, evs, raws = [], [], []
    for meta_path in sorted(CACHE.glob("*_meta.json")):
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        tag = meta_path.name[: -len("_meta.json")]
        o = pd.read_parquet(CACHE / f"{tag}_out.parquet")
        o = o[(o["pos_lon"] > EDGE_M) & (o["pos_lon"] < m["length_m"] - EDGE_M)]
        keys = {"recording": m["recording"], "campaign": CAMPAIGNS[m["campaign"]],
                "direction": m["direction"]}  # fmt: skip
        e = pd.read_parquet(CACHE / f"{tag}_events.parquet")
        if EXCLUDE:
            import exclusions

            o, info = exclusions.apply(o, m["recording"], m["direction"], "lane_fixed")
            o = o.assign(id_front=o["id_front"].where(~o["id_front"].isin(info["off_lane_ids"])))
            e = exclusions.filter_events(e, m["recording"], m["direction"], set(info["off_lane_ids"]))
        outs.append(o.assign(**keys))
        if len(e):
            evs.append(e.rename(columns={"direction": "event_direction"}).assign(**keys))
        raws.append(pd.read_parquet(CACHE / f"{tag}_rawacc.parquet").assign(**keys))
    return pd.concat(outs, ignore_index=True), pd.concat(evs, ignore_index=True), pd.concat(raws, ignore_index=True)


def jerk(out: pd.DataFrame) -> pd.Series:
    d = out.sort_values(["campaign", "recording", "direction", "id", "datum"])
    k = [d["campaign"], d["recording"], d["direction"], d["id"]]
    dt = d.groupby(k)["datum"].diff().dt.total_seconds()
    return (d.groupby(k)["acceleration"].diff() / dt).rename("jerk")


def lane_changes(out: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Lane changes without ``near_road_end`` with class, duration and crossing position."""
    lc = ev[ev["event_type"] == "lane_change"].copy()
    if "near_road_end" in lc:
        lc = lc[~lc["near_road_end"].fillna(False).astype(bool)]
    lc["group"] = lc["class"].map(group)
    lc["duration_s"] = (pd.to_datetime(lc["time_end"]) - pd.to_datetime(lc["time_start"])).dt.total_seconds()
    return lc[lc["group"].isin(["car", "HGV"])]


def car_following(out: pd.DataFrame, min_s=15.0, max_lat_m=2.0, max_gap_m=None, max_dv_ms=None,
                  exclude_standstill=False) -> pd.DataFrame:  # fmt: skip
    """Car-following samples after the FollowNet criteria (Chen et al. 2023, Sci. Data 10:828): the leader is
    the same throughout, the event lasts at least ``min_s`` (15 s) and the lateral distance of follower and
    leader stays below ``max_lat_m`` (2 m). Optional variants (not FollowNet): net gap below ``max_gap_m``,
    |relative speed| below ``max_dv_ms``, ``exclude_standstill`` (mean speed below 2 m/s or standstill below
    0.2 m/s for more than 5 s). Returns the samples with the net time gap ``gap_s`` and the leader-follower
    ``pair``."""
    keys = ["campaign", "recording", "direction"]
    d = out[out["id_front"].notna() & (out["clearance_front"] > 0)].copy()
    lead = out[[*keys, "id", "datum", "speed", "class", "pos_lat"]].rename(
        columns={"id": "id_front", "speed": "speed_front", "class": "class_front", "pos_lat": "lat_front"}
    )
    d["id_front"] = d["id_front"].astype(out["id"].dtype)
    d = d.merge(lead, on=[*keys, "id_front", "datum"], how="inner")
    d["dv_ms"] = (d["speed_front"] - d["speed"]) / 3.6
    d = d.sort_values([*keys, "id", "datum"]).reset_index(drop=True)
    ok = (d["pos_lat"] - d["lat_front"]).abs() < max_lat_m
    if max_gap_m is not None:
        ok &= d["clearance_front"] < max_gap_m
    if max_dv_ms is not None:
        ok &= d["dv_ms"].abs() < max_dv_ms
    ok = ok.to_numpy()
    veh = [d[k] for k in keys] + [d["id"]]
    new_veh = d.groupby(veh, sort=False).cumcount().to_numpy() == 0
    same_lead = d["id_front"].to_numpy()[1:] == d["id_front"].to_numpy()[:-1]
    gap_t = np.diff(d["datum"].to_numpy()).astype("timedelta64[ms]").astype(float) / 1000.0
    brk = np.r_[True, ~same_lead | (gap_t > 0.25)] | new_veh | ~ok
    d = d.assign(run=np.cumsum(brk))[ok]
    g = d.groupby("run")
    dur = g["datum"].transform(lambda x: (x.max() - x.min()).total_seconds())
    v_ms = d["speed"] / 3.6
    mean_v = v_ms.groupby(d["run"]).transform("mean")
    stand = (v_ms < 0.2).groupby(d["run"]).transform("sum") * 0.1  # s at 10 Hz (upper bound of the longest stop)
    keep = dur >= min_s
    if exclude_standstill:  # sensitivity variant, not a FollowNet criterion
        keep &= (mean_v >= 2.0) & (stand <= 5.0) & (v_ms > 0.5)
    d = d[keep & (v_ms > 0.5)].copy()  # time gap needs a moving follower
    d["gap_s"] = d["clearance_front"] / (d["speed"] / 3.6)
    fg, lg = d["class"].map(group), d["class_front"].map(group)
    names = {("car", "car"): "car-car", ("car", "HGV"): "car behind HGV", ("HGV", "car"): "HGV behind car",
             ("HGV", "HGV"): "HGV-HGV"}  # fmt: skip
    d["pair"] = [names.get((f, ld)) for f, ld in zip(fg, lg)]
    return d[d["pair"].notna()]


def all_following_gaps(out: pd.DataFrame) -> pd.DataFrame:
    """Definition of ``campaign_distributions.py`` (same leader >= 5 s, no speed/distance limits) for the comparison with the old numbers."""
    from distributions import time_gaps

    rows = []
    cls = out[["campaign", "recording", "direction", "id", "class"]].drop_duplicates(
        ["campaign", "recording", "direction", "id"]
    )
    for (c, r, dr), g in out.groupby(["campaign", "recording", "direction"]):
        cl = cls[(cls["recording"] == r) & (cls["direction"] == dr)].set_index("id")["class"]
        g = g.assign(pair=g["class"].map(group) + "-" + g["id_front"].map(cl).map(group))
        for pair, gg in g[g["id_front"].notna()].groupby("pair"):
            rows.append(pd.DataFrame({"campaign": c, "pair": pair, "gap_s": time_gaps(gg)}))
    return pd.concat(rows, ignore_index=True)


def iqr(x) -> str:
    q = np.percentile(x, [25, 50, 75]) if len(x) else [np.nan] * 3
    return f"{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}]"


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6})  # fmt: skip
    return plt


def density(x, bins):
    h, e = np.histogram(x, bins=bins, density=True)
    return (e[:-1] + e[1:]) / 2, h


def panel_a(ax, out, raw):
    bins = np.linspace(-4, 4, 81)
    x, h = density(raw["acc"][(raw["acc"] > -4) & (raw["acc"] < 4)], bins)
    ax.plot(x, np.where(h > 0, h, np.nan), color="0.6", lw=0.6, label="provider (finite diff.)")
    for cls in ("car", "HGV"):
        a = out.loc[out["class"].map(group) == cls, "acceleration"].dropna()
        x, h = density(a[(a > -4) & (a < 4)], bins)
        ax.plot(x, np.where(h > 0, h, np.nan), color=COLORS[cls], lw=1.0, label=cls)
    ax.set_yscale("log")
    ax.set_xlim(-4, 4)
    ax.set_xlabel("acceleration [m/s²]")
    ax.set_ylabel("density [s²/m]")
    ax.set_ylim(1e-5, 30)
    ax.legend(frameon=False, loc="upper left", fontsize=5.5, handlelength=1.2, borderaxespad=0.2)


def panel_b(ax, lc):
    """ECDF of the lane-change durations; HGVs of campaigns 1a + 2 only with n >= 100."""
    c1b = lc["campaign"].eq(C1B)
    curves = [("cars, campaigns 1a + 2", ~c1b & (lc["group"] == "car"), COLORS["car"], "-"),
              ("cars, campaign 1b", c1b & (lc["group"] == "car"), COLORS["car"], "--"),
              ("HGVs, campaign 1b", c1b & (lc["group"] == "HGV"), COLORS["HGV"], "--"),
              ("HGVs, campaigns 1a + 2", ~c1b & (lc["group"] == "HGV"), COLORS["HGV"], "-")]  # fmt: skip
    for label, sel, col, ls in curves:
        x = np.sort(lc.loc[sel, "duration_s"].to_numpy())
        if len(x) < 100:
            continue
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, ls=ls, lw=1.0, label=label)
    hd = json.loads(HIGHD.read_text(encoding="utf-8")) if HIGHD.exists() else None
    if hd and len(hd["lc_durations_ecdf"].get("car", [])) >= 100:
        x = np.asarray(hd["lc_durations_ecdf"]["car"])  # 201 quantiles (highD licence: aggregates only)
        ax.plot(x, np.linspace(0, 1, len(x)), ls="-", label="cars, highD", **HIGHD_STYLE)
    ax.axvline(LC_FILTER_S, color="0.3", ls=":", lw=0.8)
    ax.text(LC_FILTER_S + 0.3, 0.97, "3 s filter", fontsize=5.5, color="0.3", ha="left", va="top")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 1)
    ax.set_xlabel("lane-change duration [s]")
    ax.set_ylabel("ECDF [–]")
    ax.legend(frameon=False, loc="lower right", fontsize=5.5, handlelength=1.6, borderaxespad=0.2)


PAIR_COLORS = {"car-car": COLORS["car"], "car behind HGV": "#7f3fbf", "HGV behind car": COLORS["HGV"],
               "HGV-HGV": "#8c564b"}  # fmt: skip
GROUP_STYLE = {"campaigns 1a + 2": "-", "campaign 1b": "--"}


def panel_c1(ax, cf, max_curves=6, min_n=2000):
    """ECDF of the net time gap in car following: colour = leader-follower pair, line style = campaign group."""
    from matplotlib.lines import Line2D

    c1b = cf["campaign"].eq(C1B)
    curves = []
    for pair in PAIR_COLORS:
        for grp, sel in (("campaigns 1a + 2", ~c1b), ("campaign 1b", c1b)):
            x = np.sort(cf.loc[sel & (cf["pair"] == pair), "gap_s"].to_numpy())
            if len(x) >= min_n:
                curves.append((pair, grp, x))
    curves = curves[:max_curves]  # HGV-HGV (last) is dropped first
    for pair, grp, x in curves:
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=PAIR_COLORS[pair], ls=GROUP_STYLE[grp], lw=1.0)
    hd = json.loads(HIGHD.read_text(encoding="utf-8")) if HIGHD.exists() else None
    styles = dict(GROUP_STYLE)
    if hd:
        for pair, ls in (("car-car", "-"), ("car behind HGV", "-.")):
            q = hd["gap_ecdf"].get(pair)
            if q:
                ax.plot(q, np.linspace(0, 1, len(q)), ls=ls, **HIGHD_STYLE)
        styles["highD (car-car –, behind HGV –·)"] = "-"
    pairs = list(dict.fromkeys(p for p, _, _ in curves))
    styles = {k if not k.startswith("highD") else "highD": v for k, v in styles.items()}
    handles = [Line2D([], [], color=PAIR_COLORS[p], lw=1.2) for p in pairs]
    handles += [Line2D([], [], color="0.55" if k == "highD" else "0.3", ls=s, lw=1.0) for k, s in styles.items()]
    ax.legend(handles, pairs + list(styles), frameon=False, loc="lower right", ncol=1, fontsize=5.2, handlelength=1.5,
              columnspacing=0.8, borderaxespad=0.2)  # fmt: skip
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 1)
    ax.set_xlabel("net time gap [s]")
    ax.set_ylabel("ECDF [–]")
    return [(p, g, len(x)) for p, g, x in curves]


def fig_c2(plt, cf):
    cc = cf[cf["pair"] == "car-car"]
    fig, ax = plt.subplots(figsize=(80 * MM, 50 * MM))
    h = ax.hist2d(cc["speed"], cc["gap_s"].clip(upper=6), bins=[np.linspace(0, 160, 65), np.linspace(0, 6, 49)],
                  cmap="Blues", density=True, norm=__import__("matplotlib").colors.LogNorm())  # fmt: skip
    med = cc.groupby(pd.cut(cc["speed"], np.arange(0, 170, 10)), observed=True)["gap_s"].median()
    ax.plot([i.mid for i in med.index], med.to_numpy(), color="k", lw=1.0, label="median")
    fig.colorbar(h[3], ax=ax, label="density")
    ax.set_xlabel("speed [km/h]")
    ax.set_ylabel("net time gap [s]")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FINAL / f"fig2_quality_c2{SUFFIX}.{ext}", **kw)
    plt.close(fig)


def fig_d(plt, out):
    """Optional: Edie speed map (50 m x 60 s, mean of the 10 Hz sample speeds = distance / time), site1b_r06 dir1,
    lane 1, with the camera seams (``seams.csv``, ``seam_candidate``)."""
    from campaign_distributions import edie

    o = out[(out["recording"] == "site1b_r06") & (out["direction"] == "pos")]
    if o.empty:
        return None
    ed = edie(o)
    ed = ed[(ed["lane_fixed"] == 1) & (ed["n"] >= 10)]
    pv = ed.pivot_table(index="xbin", columns="tbin", values="v_kmh")
    fig, ax = plt.subplots(figsize=(80 * MM, 50 * MM))
    m = ax.pcolormesh(pv.columns * 60 / 60.0, pv.index + 25, pv.to_numpy(), cmap="RdYlGn", vmin=0, vmax=130,
                      shading="nearest")  # fmt: skip
    fig.colorbar(m, ax=ax, label="speed [km/h]")
    seams_file = RESULTS / "seams.csv"  # diagnostic output of seams.py; without it no seam lines are drawn
    seams = (
        pd.read_csv(seams_file)
        if seams_file.exists()
        else pd.DataFrame(columns=["recording", "direction", "seam_candidate", "s_m"])
    )
    seams = seams[
        (seams["recording"] == "site1b_r06") & (seams["direction"] == "pos") & seams["seam_candidate"].astype(bool)
    ]
    for s in seams["s_m"]:
        ax.axhline(s, color="k", lw=0.6, ls="--")
    ax.set_xlabel("time [min]")
    ax.set_ylabel("position s [m]")
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FINAL / f"fig2d_speed_map{SUFFIX}.{ext}", **kw)
    plt.close(fig)
    return True


def numbers(out, raw, lc, cf, cf_sens, p6gaps) -> list:
    out = out.assign(group=out["class"].map(group), jerk=jerk(out))
    lines = ["# Numbers for Figure 2", ""]
    # (a)
    rows = []
    for (c, g), d in out[out["group"].isin(["car", "HGV"])].groupby(["campaign", "group"]):
        a = d["acceleration"].dropna()
        p = np.percentile(a, [1, 5, 50, 95, 99])
        rows.append({"campaign": c, "class": g, "n": len(a), **{f"a_p{q}": v for q, v in zip((1, 5, 50, 95, 99), p)},
                     "abs_jerk_p99": float(np.nanpercentile(d["jerk"].abs(), 99)),
                     "share_abs_a_ge_4": float((a.abs() >= 4).mean())})  # fmt: skip
    for g, d in raw.groupby("group"):
        p = np.percentile(d["acc"], [1, 5, 50, 95, 99])
        rows.append({"campaign": "all (provider finite diff.)", "class": g, "n": len(d),
                     **{f"a_p{q}": v for q, v in zip((1, 5, 50, 95, 99), p)},
                     "abs_jerk_p99": float(np.percentile(np.abs(d["jerk"]), 99)),
                     "share_abs_a_ge_4": float((d["acc"].abs() >= 4).mean())})  # fmt: skip
    lines += ["## (a) Acceleration (m/s²) and jerk (m/s³) percentiles", "",
              to_markdown(pd.DataFrame(rows).set_index(["campaign", "class"]), "{:.3g}"), ""]  # fmt: skip
    # (b)
    rows = []
    # group labels sort as before: campaigns 1a + 2 first
    lc = lc.assign(grp=np.where(lc["campaign"] == C1B, C1B, "Site 1, campaign 1a + Site 2"))
    for (grp, g), d in lc.groupby(["grp", "group"]):
        x = d["duration_s"]
        q = np.percentile(x, [25, 50, 75])
        rows.append({"group": grp, "class": g, "n": len(x), "median_s": q[1], "iqr_s": f"{q[0]:.2f}-{q[2]:.2f}",
                     "share_below_4s": float((x < 4).mean())})  # fmt: skip
    for (c, g), d in lc.groupby(["campaign", "group"]):
        x = d["duration_s"]
        rows.append({"group": c, "class": g, "n": len(x), "median_s": float(np.median(x)),
                     "iqr_s": "-", "share_below_4s": float((x < 4).mean())})  # fmt: skip
    lines += ["## (b) Lane-change durations (without near_road_end)", "",
              to_markdown(pd.DataFrame(rows).set_index(["group", "class"]), "{:.3g}"), ""]  # fmt: skip

    # (c)
    def gap_table(df):
        rows = []
        for (c, p), d in df.groupby(["campaign", "pair"]):
            rows.append({"campaign": c, "pair": p, "n": len(d), "median [IQR] (s)": iqr(d["gap_s"])})
        return pd.DataFrame(rows).set_index(["campaign", "pair"])

    lines += ["## (c) Net time gap in car following (median [IQR], s)", "",
              f"Definition (FollowNet exactly, Chen et al. 2023): same leader ≥ {CF['min_s']:.0f} s and lateral distance "
              f"follower–leader < {CF['max_lat_m']:.0f} m (we use the lateral distance, not the lane label); net gap = "
              "bumper-to-bumper clearance, time gap = net gap / follower speed.", "",
              to_markdown(gap_table(cf)), ""]  # fmt: skip
    rows = []
    for label, d in cf_sens.items():
        for (c, p), g in d.groupby(["campaign", "pair"]):
            rows.append(
                {"limits": label, "campaign": c, "pair": p, "median_s": float(np.median(g["gap_s"])), "n": len(g)}
            )
    sens = pd.DataFrame(rows).pivot_table(index=["campaign", "pair"], columns="limits", values="median_s")
    sens["range_s"] = sens.max(axis=1) - sens.min(axis=1)
    contrast = []
    for label, d in cf_sens.items():
        for c, g in d.groupby("campaign"):
            m = g.groupby("pair")["gap_s"].median()
            if {"car-car", "car behind HGV"} <= set(m.index):
                contrast.append(
                    {"limits": label, "campaign": c, "car behind HGV - car-car (s)": m["car behind HGV"] - m["car-car"]}
                )
    con = pd.DataFrame(contrast).pivot_table(index="campaign", columns="limits", values="car behind HGV - car-car (s)")
    stable = bool((sens["range_s"] <= 0.3).all())
    lines += [
        "### Sensitivity of the medians (one threshold at a time, ±50 %; s)",
        "",
        to_markdown(sens, "{:.3g}"),
        "",
        f"Largest range of a median over the variants: {sens['range_s'].max():.2f} s → "
        + (
            "medians can be reported."
            if stable
            else "medians vary by more than 0.3 s: report shape and class contrast."
        ),
        "",
        "### Class contrast: median gap of cars behind HGVs minus cars behind cars (s)",
        "",
        to_markdown(con, "{:+.2f}"),
        "",
    ]
    lines += ["### Distribution definition (same leader ≥ 5 s only, as in the method comparison)", "",
              to_markdown(p6gaps.groupby(["campaign", "pair"])["gap_s"].agg(n="size", median="median"), "{:.3g}"), ""]  # fmt: skip
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="rerun the default chain and refill the cache")
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.refresh or not any(CACHE.glob("*_meta.json")):
        recs = recordings()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, list(recs.items())))
    out, ev, raw = load_cache()
    lc = lane_changes(out, ev)
    cf = car_following(out, **CF)
    cf_sens = {"reference": cf}
    for key in CF:  # one threshold at a time, -50 % / +50 %
        for f in (0.5, 1.5):
            cf_sens[f"{key} x{f}"] = car_following(out, **{**CF, key: CF[key] * f})
    cf_sens["variant: + gap < 100 m, no standstill"] = car_following(
        out, **CF, max_gap_m=100.0, exclude_standstill=True
    )
    cf_sens["steady |dv| < 1.52 m/s (VERIFY source)"] = car_following(out, **CF, max_dv_ms=1.52)
    p6gaps = all_following_gaps(out)
    FINAL.mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(160 * MM, 50 * MM))
    panel_a(axes[0], out, raw)
    panel_b(axes[1], lc)
    panel_c1(axes[2], cf)
    for ax, lab in zip(axes, "abc"):
        ax.text(-0.22, 1.02, f"({lab})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    fig.tight_layout(w_pad=1.0)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FINAL / f"fig2_quality{SUFFIX}.{ext}", **kw)
    plt.close(fig)
    fig_c2(plt, cf)
    has_d = fig_d(plt, out)
    lines = numbers(out, raw, lc, cf, cf_sens, p6gaps)
    lines += [f"Chain: {CHAIN} HGV correction.", "", "## Figures", "", f"- `figures/paper/final/fig2_quality{SUFFIX}.{{pdf,png}}` (panels a, b, c1)",
              f"- `figures/paper/final/fig2_quality_c2{SUFFIX}.{{pdf,png}}` (variant c2)"]  # fmt: skip
    if has_d:
        lines.append("- `figures/paper/final/fig2d_speed_map.{pdf,png}` (optional d)")
    (RESULTS / f"fig2_numbers{SUFFIX}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lc.to_parquet(CACHE / "lane_changes.parquet")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
