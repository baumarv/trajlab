# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Kinematic and behavioural distributions per recording, Edie speed heat maps.

Per recording and direction (10 Hz input, every third frame) two runs:

* the default chain of these evaluations: restricted GMM, heuristic Step 5, Montanino & Punzo (0.5 Hz), HGV
  correction ``class_offset_empirical``, stitching of ``stitch_choice.json``, surroundings on;
* the same with Savitzky-Golay kinematics (lanes off), for the kinematics comparison.

Quantities (rows more than 30 m from the section ends):

* longitudinal acceleration and jerk: raw finite differences of the projected 10 Hz positions,
  Savitzky-Golay, Montanino & Punzo;
* net time gap ``clearance_front / speed`` in car following (same leader >= 5 s), by class pair
  (follower-leader: car-car, car-HGV, HGV-car, HGV-HGV);
* lane-change duration ``time_end - time_start`` (events with ``near_road_end`` excluded), by class;
* Edie speed per lane in 50 m x 60 s cells (``sum(speed dt) / sum(dt)``).

Writes ``<out>/results/campaign_distributions.csv`` (per recording, direction, quantity, variant),
``campaign_distributions_summary.md``, ``campaign_edie.parquet`` and figures ``figures/paper/campaign_*`` (pooled distributions by
campaign; Edie heat maps of three recordings with the camera seams of ``seams.csv``).
"""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIGURES, RESULTS, config_from, to_markdown  # noqa: E402
from recordings import label, load_recording, recordings, site_dict  # noqa: E402

EDGE_M = 30.0
HGV = ("Heavy Vehicle", "Bus", "Trailer")
SAMPLE = 20000
# congested (site1b_r06 dir1 49 %, site1b_r05 dir1 25 % of the rows below 60 km/h), camera hand-over, free flow
HEATMAPS = [("site1b_r06", "pos"), ("site1b_r05", "pos"), ("site1b_r02", "pos"), ("site2_r07", "pos")]
plt.rcParams.update({"font.size": 7, "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 300})


def merge(*dicts) -> dict:
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def group(c) -> str:
    return "HGV" if c in HGV else "car"


def summary(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
    return {"n": len(x), "p01": q[0], "p05": q[1], "q25": q[2], "median": q[3], "q75": q[4], "p95": q[5], "p99": q[6]}


def edie(out: pd.DataFrame, dx: float = 50.0, dt_s: float = 60.0) -> pd.DataFrame:
    t0 = out["datum"].min()
    d = out[out["lane_fixed"] >= 0].assign(
        xbin=(out["pos_lon"] // dx * dx).astype(int), tbin=((out["datum"] - t0).dt.total_seconds() // dt_s).astype(int)
    )  # fmt: skip
    g = d.groupby(["lane_fixed", "xbin", "tbin"])["speed"]
    return pd.DataFrame({"v_kmh": g.mean(), "n": g.size()}).reset_index()


def run(args) -> tuple:
    key, info = args
    warnings.filterwarnings("ignore")
    import trajlab
    from distributions import jerk_of, lane_change_stats, raw_acc_jerk, time_gaps

    raw = load_recording(key)
    refs = trajlab.estimate_ref_lines(raw)
    stitch = json.loads((RESULTS / "stitch_choice.json").read_text(encoding="utf-8"))
    rows, samples, edies = [], [], []
    for sign, ref in zip((1, -1), refs):
        if ref is None:
            continue
        direction = "pos" if sign > 0 else "neg"
        sub = raw[raw["orientation"] == sign]
        base = merge(site_dict(info["site"], direction), {
            "resampling": {"rate_hz": None}, "perspective": {"correction": "class_offset_empirical"},
            "stitching": {"enabled": True, "stages": stitch["stages"]},
        })  # fmt: skip
        res = trajlab.run_pipeline_detailed(sub, ref, config_from(base))
        out, events = res.tracks, res.events
        sg = trajlab.run_pipeline(sub, ref, config_from(merge(base, {
            "kinematics": {"method": "savgol"}, "lanes": {"enabled": False}, "lane_change": {"enabled": False},
            "surroundings": {"enabled": False},
        })))  # fmt: skip
        proj = pd.DataFrame(trajlab.processing.project_onto_centerline(sub, ref))
        length = float(out["pos_lon"].max())
        inner = lambda d: d[(d["pos_lon"] > EDGE_M) & (d["pos_lon"] < length - EDGE_M)]  # noqa: E731
        out, sg, proj = inner(out), inner(sg), inner(proj)
        a_raw, j_raw = raw_acc_jerk(proj)
        series = {("acceleration", "raw"): a_raw, ("jerk", "raw"): j_raw,
                  ("acceleration", "Savitzky-Golay"): sg["acceleration"].to_numpy(), ("jerk", "Savitzky-Golay"): jerk_of(sg),  # noqa: E501
                  ("acceleration", "Montanino & Punzo"): out["acceleration"].to_numpy(),
                  ("jerk", "Montanino & Punzo"): jerk_of(out)}  # fmt: skip
        cls = out.groupby("id")["class"].first()
        tg = out.sort_values(["id", "datum"]).assign(
            pair=lambda d: d["class"].map(group) + "-" + d["id_front"].map(cls).map(group)
        )  # noqa: E501
        for pair, g in tg[tg["id_front"].notna()].groupby("pair"):
            series[("time_gap", pair)] = time_gaps(g)
        ev = (
            events[
                (events["event_type"] == "lane_change")
                & ~events.get("near_road_end", pd.Series(False, index=events.index)).fillna(False)
            ]
            if len(events)
            else events
        )  # noqa: E501
        lcs = lane_change_stats(out, ev)
        if len(lcs):
            lc_cls = ev["id"].map(cls).map(group).to_numpy()[: len(lcs)]
            for c in ("car", "HGV"):
                series[("lc_duration", c)] = lcs["duration_s"].to_numpy()[lc_cls == c]
        rng = np.random.default_rng(0)
        for (q, var), x in series.items():
            x = np.asarray(x, dtype=float)
            rows.append({"recording": key, "campaign": info["campaign"], "site": info["site"], "direction": direction,
                         "quantity": q, "variant": var, **summary(x)})  # fmt: skip
            x = x[np.isfinite(x)]
            if len(x):
                samples.append(pd.DataFrame({"campaign": info["campaign"], "quantity": q, "variant": var,  # noqa: E501
                                             "value": rng.choice(x, size=min(len(x), SAMPLE), replace=False)}))  # fmt: skip  # noqa: E501
        edies.append(edie(out).assign(recording=key, direction=direction))
    print(key, "done", flush=True)
    return rows, samples, edies


def plot_distributions(samples: pd.DataFrame):
    specs = {"acceleration": (np.linspace(-4, 4, 81), "a [m/s²]"), "jerk": (np.linspace(-15, 15, 121), "jerk [m/s³]"),
             "time_gap": (np.linspace(0, 6, 61), "net time gap [s]"), "lc_duration": (np.linspace(0, 15, 61), "lane-change duration [s]")}  # fmt: skip  # noqa: E501
    for q, (bins, xlabel) in specs.items():
        s = samples[samples["quantity"] == q]
        camps = sorted(s["campaign"].unique())
        fig, axes = plt.subplots(1, len(camps), figsize=(170 / 25.4, 55 / 25.4), sharey=True, constrained_layout=True)
        for ax, c in zip(np.atleast_1d(axes), camps):
            for var, g in s[s["campaign"] == c].groupby("variant"):
                ax.hist(
                    np.clip(g["value"], bins[0], bins[-1]), bins=bins, density=True, histtype="step", label=var, lw=0.8
                )
            ax.set_title(c)
            ax.set_xlabel(xlabel)
            if q in ("acceleration", "jerk"):
                ax.set_yscale("log")
        np.atleast_1d(axes)[0].set_ylabel("density")
        np.atleast_1d(axes)[-1].legend(fontsize=6)
        (FIGURES / "paper").mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / "paper" / f"campaign_{q}.pdf")
        fig.savefig(FIGURES / "paper" / f"campaign_{q}.png")
        plt.close(fig)


def plot_heatmaps(ed: pd.DataFrame):
    seams = pd.read_csv(RESULTS / "seams.csv") if (RESULTS / "seams.csv").exists() else pd.DataFrame()
    for key, direction in HEATMAPS:
        e = ed[(ed["recording"] == key) & (ed["direction"] == direction) & (ed["n"] >= 20)]
        lanes = sorted(e["lane_fixed"].unique())
        if not lanes:
            continue
        fig, axes = plt.subplots(1, len(lanes), figsize=(170 / 25.4, 60 / 25.4), sharey=True, constrained_layout=True)
        for ax, lane in zip(np.atleast_1d(axes), lanes):
            p = e[e["lane_fixed"] == lane].pivot(index="xbin", columns="tbin", values="v_kmh")
            im = ax.pcolormesh(p.columns, p.index, p.to_numpy(), cmap="RdYlGn", vmin=0, vmax=130, shading="auto")
            if len(seams):
                sb = seams[(seams["recording"] == key) & (seams["direction"] == direction) & seams["seam_candidate"]]
                for s in sb["s_m"]:
                    ax.axhline(s, color="k", lw=0.5, ls="--")
            ax.set_title(f"lane {lane}")
            ax.set_xlabel("t [min]")
        np.atleast_1d(axes)[0].set_ylabel("s [m]")
        fig.colorbar(im, ax=axes, label="Edie speed [km/h]", shrink=0.8)
        fig.suptitle(f"{label(key, direction)} (dashed: camera seams)", fontsize=7)
        name = f"{key}_{direction}"
        fig.savefig(FIGURES / "paper" / f"campaign_edie_{name}.pdf")
        fig.savefig(FIGURES / "paper" / f"campaign_edie_{name}.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--plots-only", action="store_true", help="redraw from the saved samples / Edie cells")
    args = parser.parse_args()
    if args.plots_only:
        samples = pd.read_parquet(RESULTS / "campaign_samples.parquet")
        ed = pd.read_parquet(RESULTS / "campaign_edie.parquet")
    else:
        recs = recordings()
        keys = args.only or list(recs)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            res = list(pool.map(run, [(k, recs[k]) for k in keys]))
        table = pd.DataFrame([r for rows, _, _ in res for r in rows])
        table.to_csv(RESULTS / "campaign_distributions.csv", index=False)
        samples = pd.concat([s for _, ss, _ in res for s in ss], ignore_index=True)
        samples.to_parquet(RESULTS / "campaign_samples.parquet")
        ed = pd.concat([e for _, _, es in res for e in es], ignore_index=True)
        ed.to_parquet(RESULTS / "campaign_edie.parquet")
    plot_distributions(samples)
    plot_heatmaps(ed)
    pooled = (
        samples.groupby(["quantity", "campaign", "variant"])["value"]
        .apply(lambda x: pd.Series(summary(x.to_numpy())))
        .unstack()
    )  # noqa: E501
    cols = ["n", "p01", "q25", "median", "q75", "p99"]
    lines = ["# Distributions per campaign (sites 1 and 2; default chain)", "",
             "Pooled samples (≤ 20 000 per recording, direction and variant). Per-recording values: "
             "`campaign_distributions.csv`.", ""]  # fmt: skip
    for q in ("acceleration", "jerk", "time_gap", "lc_duration"):
        if q in pooled.index.get_level_values(0):
            lines += [f"## {q}", "", to_markdown(pooled.loc[q][cols], "{:.3g}"), ""]
    lc = samples[samples["quantity"] == "lc_duration"]
    short = lc.groupby(["campaign", "variant"])["value"].agg(n="size", share_below_4s=lambda x: float((x < 4.0).mean()))
    lines += ["## Short lane changes (< 4 s; a real lane change takes 4-8 s)", "", to_markdown(short, "{:.3g}"), "",
              "A second mode at 1.5-4 s (campaign 1b cars and HGVs, campaign 2 HGVs) points to lateral jumps (camera seams, "
              "non-constant HGV offset) counted as lane changes, not to manoeuvres.", ""]  # fmt: skip
    (RESULTS / "campaign_distributions_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
