# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Distributions of derived behavioural quantities (ECDF + step histograms).

Quantities and variants:

* longitudinal acceleration and jerk: raw finite differences, Savitzky-Golay,
  Montanino & Punzo (recording site1a_r01);
* net time gap to the leader (clearance / speed), car-following only (same
  leader for >= 5 s): Savitzky-Golay vs. M&P (heuristic lanes) and heuristic
  vs. HMM (M&P) (site1a_r01);
* lane-change duration (time_end - time_start) and peak lateral speed per
  lane change: heuristic vs. HMM, merges (lane 0 -> 1) separately from
  open-road lane changes (exiD, clean level; site 1 has no auxiliary lane).

Reference curves (cleaned data from comparable German motorways, not ground
truth): exiD as provided (``lonAcceleration``, jerk from it, ``leadTHW``,
peak lateral speed within +-2.5 s of a ``laneChange`` flag from the
derivative of ``latLaneCenterOffset``; exiD's ``latVelocity`` is in the
vehicle frame).

Summary statistics (median, IQR, 1st/99th percentile) and the Wasserstein
distance of every variant to the reference; no winner is declared. The open
question merge vs. open road is answered with a bootstrap CI (2000
resamples) of the difference of the medians.

Writes ``docs/ant2027/results/distributions.csv`` / ``distributions.md`` /
``merge_vs_open_road.json`` and four figures ``figures/paper/j_*``.
"""

import json
from trajlab import env as tl_env
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

from common import FIGURES, RESULTS, config_from, to_markdown  # noqa: E402

PAPER = FIGURES / "paper"
STYLE = {"raw differences": "#bbbbbb", "Savitzky-Golay": "#1f77b4", "Montanino & Punzo": "#d62728",
         "heuristic": "#1f77b4", "HMM": "#d62728", "exiD (provided)": "black"}  # fmt: skip


# ----------------------------------------------------------------------------- data
def site1a_runs(direction: str) -> dict:
    """Runs of recording site1a_r01 in one direction (``pos`` / ``neg``), read through ``recordings.load_recording``."""
    warnings.filterwarnings("ignore")
    import trajlab
    from recordings import load_recording, site_dict

    raw = load_recording("site1a_r01", decimate=1)
    ref_pos, ref_neg = trajlab.estimate_ref_lines(raw)
    gdf = raw[raw["orientation"] > 0] if direction == "pos" else raw[raw["orientation"] < 0]
    ref = ref_pos if direction == "pos" else ref_neg
    site = site_dict("site1", direction)  # site file (lanes only)
    base = {"lanes": site["lanes"]}
    out = {}
    for name, extra in (("sg_heur", {"kinematics": {"method": "savgol"}}), ("mp_heur", {}),
                        ("mp_hmm", {"lanes": {**site["lanes"], "assignment_method": "hmm"}})):  # fmt: skip
        cfg = config_from({**base, **extra})
        res = trajlab.run_pipeline_detailed(gdf, ref, cfg)
        out[name] = (res.tracks, res.events)
    proj = trajlab.processing.project_onto_centerline(gdf, ref)
    out["raw"] = proj[["id", "datum", "pos_lon"]]
    return out


def exid_runs(args) -> dict:
    rec, direction = args
    warnings.filterwarnings("ignore")
    import trajlab
    from trajlab.io import readers as ds

    case = ds.exid_evaluation_case(rec, direction)
    if case["mapping"].excluded:
        return {}
    out = {}
    for name, method in (("heur", "heuristic"), ("hmm", "hmm")):
        cfg = config_from({**case["config"], "lanes": {**case["config"]["lanes"], "assignment_method": method}})
        res = trajlab.run_pipeline_detailed(case["gdf"], case["ref_line"], cfg)
        out[name] = (res.tracks, res.events)
    return out


def exid_reference(recordings: list) -> dict:
    """Provided exiD quantities: acceleration, jerk, time headway, peak |lateral velocity| at lane changes."""
    root = Path(tl_env.require("TRAJLAB_EXID_DIR")) / "data"
    acc, jerk, thw, peak = [], [], [], []
    for rec in recordings:
        t = pd.read_csv(root / f"{rec:02d}_tracks.csv",
                        usecols=["trackId", "frame", "lonAcceleration", "latLaneCenterOffset", "laneChange", "leadTHW", "leadId"])  # fmt: skip  # noqa: E501
        fr = float(pd.read_csv(root / f"{rec:02d}_recordingMeta.csv")["frameRate"].iloc[0])
        t = t.sort_values(["trackId", "frame"])
        acc.append(t["lonAcceleration"].to_numpy()[::3])
        j = t.groupby("trackId")["lonAcceleration"].diff() * fr
        jerk.append(j.dropna().to_numpy()[::3])
        cf = t[t["leadId"] >= 0]
        run = cf.groupby("trackId")["leadId"].transform(
            lambda s: s.groupby((s != s.shift()).cumsum()).transform("size")
        )
        thw.append(cf.loc[(run >= 5 * fr) & (cf["leadTHW"] > 0), "leadTHW"].to_numpy()[::3])
        for _, g in t.groupby("trackId"):
            idx = np.flatnonzero(g["laneChange"].to_numpy() == 1)
            # Lateral speed relative to the road: derivative of the offset to the lanelet centre, without the
            # jump where the lanelet changes (exiD's latVelocity is in the vehicle frame).
            step = np.diff(g["latLaneCenterOffset"].to_numpy(), prepend=np.nan)
            step[np.abs(step) > 0.5] = np.nan
            lv = np.abs(np.nan_to_num(step * fr))
            for i in idx:
                w = int(2.5 * fr)
                peak.append(lv[max(0, i - w) : i + w + 1].max())
    return {"acceleration": np.concatenate(acc), "jerk": np.concatenate(jerk), "time_gap": np.concatenate(thw),
            "peak_lat_speed": np.asarray(peak)}  # fmt: skip


# ----------------------------------------------------------------------------- quantities
def jerk_of(df: pd.DataFrame) -> np.ndarray:
    d = df.sort_values(["id", "datum"])
    dt = d.groupby("id")["datum"].diff().dt.total_seconds()
    return (d.groupby("id")["acceleration"].diff() / dt).dropna().to_numpy()


def raw_acc_jerk(raw: pd.DataFrame) -> tuple:
    acc, jerk = [], []
    for _, g in raw.sort_values(["id", "datum"]).groupby("id"):
        t = (g["datum"] - g["datum"].iloc[0]).dt.total_seconds().to_numpy()
        if len(t) < 5:
            continue
        v = np.gradient(g["pos_lon"].to_numpy(), t)
        a = np.gradient(v, t)
        acc.append(a)
        jerk.append(np.gradient(a, t))
    return np.concatenate(acc), np.concatenate(jerk)


def time_gaps(df: pd.DataFrame, min_s: float = 5.0) -> np.ndarray:
    """Net time gap clearance_front / speed (s) where the same leader is kept for at least ``min_s``."""
    d = df.sort_values(["id", "datum"])
    d = d[d["id_front"].notna() & (d["speed"] > 5.0) & (d["clearance_front"] > 0)]
    seg = (d["id_front"] != d.groupby("id")["id_front"].shift()).cumsum()
    dur = d.groupby(seg)["datum"].transform(lambda s: (s.max() - s.min()).total_seconds())
    d = d[dur >= min_s]
    return (d["clearance_front"] / (d["speed"] / 3.6)).to_numpy()


def lane_change_stats(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Duration and peak |lateral speed| (m/s, from the 10 Hz pos_lat) of every lane change, with its kind."""
    if events is None or events.empty:
        return pd.DataFrame(columns=["duration_s", "peak_lat_speed", "kind"])
    lc = events[events["event_type"] == "lane_change"]
    d = df.sort_values(["id", "datum"])
    rows = []
    groups = dict(tuple(d.groupby("id")))
    for ev in lc.itertuples(index=False):
        g = groups.get(ev.id)
        if g is None:
            continue
        w = g[(g["datum"] >= ev.time_start) & (g["datum"] <= ev.time_end)]
        if len(w) < 3:
            continue
        t = (w["datum"] - w["datum"].iloc[0]).dt.total_seconds().to_numpy()
        vlat = np.gradient(w["pos_lat"].to_numpy(), t)
        kind = (
            "merge"
            if (ev.lane_before == 0 and ev.lane_after == 1)
            else ("open road" if min(ev.lane_before, ev.lane_after) >= 1 else "other")
        )
        rows.append({"duration_s": (pd.Timestamp(ev.time_end) - pd.Timestamp(ev.time_start)).total_seconds(),
                     "peak_lat_speed": float(np.abs(vlat).max()), "kind": kind})  # fmt: skip
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- plots and stats
def stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    q = np.percentile(x, [1, 25, 50, 75, 99]) if len(x) else [np.nan] * 5
    return {"n": len(x), "p01": q[0], "q25": q[1], "median": q[2], "q75": q[3], "p99": q[4]}


def plot(quantity: str, series: dict, bins, xlabel: str, name: str, reference: str = None) -> list:
    fig, (ax_ecdf, ax_hist) = plt.subplots(1, 2, figsize=(6.5, 2.4))
    rows = []
    ref = series.get(reference) if reference else None
    for label, x in series.items():
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        color = STYLE.get(label.split(" (")[0], STYLE.get(label))
        xs = np.sort(x)
        ax_ecdf.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=color, label=label, linewidth=1.0)
        ax_hist.hist(x, bins=bins, density=True, histtype="step", color=color, linewidth=1.0)
        row = {"quantity": quantity, "variant": label, **stats(x)}
        if ref is not None and label != reference:
            r = np.asarray(ref, dtype=float)
            row["wasserstein_to_reference"] = wasserstein_distance(x, r[np.isfinite(r)])
        rows.append(row)
    ax_ecdf.set_xlabel(xlabel)
    ax_ecdf.set_ylabel("ECDF [-]")
    ax_hist.set_xlabel(xlabel)
    ax_hist.set_ylabel("density")
    ax_ecdf.set_xlim(bins[0], bins[-1])
    ax_ecdf.legend(fontsize=6)
    for ax in (ax_ecdf, ax_hist):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / f"{name}.pdf")
    fig.savefig(PAPER / f"{name}.png", dpi=200)
    plt.close(fig)
    return rows


def bootstrap_median_diff(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    d = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.median(a) - np.median(b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    warnings.filterwarnings("ignore")
    rows = []
    from trajlab.io import readers as ds

    recs = ds.exid_recordings()
    selected = [int(g["recordingId"].min()) for _, g in recs.groupby("locationId")]
    with ProcessPoolExecutor(max_workers=10) as pool:
        s1_future = [pool.submit(site1a_runs, d) for d in ("pos", "neg")]
        exid = list(pool.map(exid_runs, [(r, d) for r in selected for d in (1, -1)]))
        s1 = [f.result() for f in s1_future]
    ref = exid_reference(selected)

    # Acceleration and jerk (site1a_r01).
    raw_acc, raw_jerk = zip(*[raw_acc_jerk(r["raw"]) for r in s1])
    acc = {"raw differences": np.concatenate(raw_acc),
           "Savitzky-Golay": np.concatenate([r["sg_heur"][0]["acceleration"].to_numpy() for r in s1]),
           "Montanino & Punzo": np.concatenate([r["mp_heur"][0]["acceleration"].to_numpy() for r in s1]),
           "exiD (provided)": ref["acceleration"]}  # fmt: skip
    rows += plot(
        "acceleration [m/s²]", acc, np.linspace(-6, 6, 121), "acceleration [m/s²]", "j_acceleration", "exiD (provided)"
    )
    jerk = {"raw differences": np.concatenate(raw_jerk),
            "Savitzky-Golay": np.concatenate([jerk_of(r["sg_heur"][0]) for r in s1]),
            "Montanino & Punzo": np.concatenate([jerk_of(r["mp_heur"][0]) for r in s1]),
            "exiD (provided)": ref["jerk"]}  # fmt: skip
    rows += plot("jerk [m/s³]", jerk, np.linspace(-20, 20, 161), "jerk [m/s³]", "j_jerk", "exiD (provided)")

    # Time gap (site1a_r01).
    gaps = {"Savitzky-Golay / heuristic": np.concatenate([time_gaps(r["sg_heur"][0]) for r in s1]),
            "Montanino & Punzo / heuristic": np.concatenate([time_gaps(r["mp_heur"][0]) for r in s1]),
            "Montanino & Punzo / HMM": np.concatenate([time_gaps(r["mp_hmm"][0]) for r in s1]),
            "exiD (provided)": ref["time_gap"]}  # fmt: skip
    rows += plot("net time gap [s]", gaps, np.linspace(0, 6, 61), "net time gap [s]", "j_time_gap", "exiD (provided)")

    # Lane changes (exiD, our pipeline): duration and peak lateral speed, merges vs. open road.
    lcs = {}
    for method, key in (("heuristic", "heur"), ("HMM", "hmm")):
        parts = [lane_change_stats(*e[key]) for e in exid if e]
        lcs[method] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    dur, peak = {}, {}
    for method, t in lcs.items():
        for kind in ("open road", "merge"):
            sel = t[t["kind"] == kind]
            dur[f"{method} ({kind})"] = sel["duration_s"].to_numpy()
            peak[f"{method} ({kind})"] = sel["peak_lat_speed"].to_numpy()
    peak["exiD (provided)"] = ref["peak_lat_speed"]
    rows += plot(
        "lane-change duration [s]", dur, np.linspace(0, 12, 49), "lane-change duration [s]", "j_lane_change_duration"
    )
    rows += plot(
        "peak lateral speed [m/s]",
        peak,
        np.linspace(0, 2.5, 51),
        "peak lateral speed [m/s]",
        "j_peak_lateral_speed",
        "exiD (provided)",
    )

    # Open question: merges vs. open-road lane changes.
    answer = {}
    for method, t in lcs.items():
        m, o = t[t["kind"] == "merge"], t[t["kind"] == "open road"]
        if len(m) < 10 or len(o) < 10:
            continue
        d_peak = bootstrap_median_diff(m["peak_lat_speed"].to_numpy(), o["peak_lat_speed"].to_numpy())
        d_dur = bootstrap_median_diff(m["duration_s"].to_numpy(), o["duration_s"].to_numpy())
        rel = d_peak[0] / np.median(o["peak_lat_speed"])
        answer[method] = {"n_merge": len(m), "n_open_road": len(o),
                          "median_peak_merge": float(np.median(m["peak_lat_speed"])),
                          "median_peak_open_road": float(np.median(o["peak_lat_speed"])),
                          "peak_diff_and_ci": d_peak, "peak_rel_diff": float(rel),
                          "median_duration_merge": float(np.median(m["duration_s"])),
                          "median_duration_open_road": float(np.median(o["duration_s"])),
                          "duration_diff_and_ci": d_dur,
                          "evidence_context_thresholds": bool(rel > 0.2 and d_peak[1] > 0 and d_dur[0] < 0)}  # fmt: skip  # noqa: E501

    table = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "distributions.csv", index=False)
    (RESULTS / "merge_vs_open_road.json").write_text(json.dumps(answer, indent=2), encoding="utf-8")
    show = table.set_index(["quantity", "variant"])
    show.index = [f"{q} / {v}" for q, v in show.index]
    show.index.name = "quantity / variant"
    text = ("# Distributions of derived quantities (addendum 2, F)\n\nRecording site1a_r01 (acceleration, jerk, time gap) "
            "and exiD clean level (lane changes); reference = exiD as provided (cleaned data, not ground truth). "
            "Generated by `scripts/ant2027/distributions.py`.\n\n" + to_markdown(show, "{:.3g}")
            + "\n## Merges vs. open-road lane changes\n\n```json\n" + json.dumps(answer, indent=2) + "\n```\n")  # fmt: skip  # noqa: E501
    (RESULTS / "distributions.md").write_text(text, encoding="utf-8")
    print(show.round(3).to_string())
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    main()
