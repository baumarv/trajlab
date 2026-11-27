# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Camera seams and broken trajectories on all drone recordings.

Per recording and direction (10 Hz input; projected, HGV offset corrected (``class_offset_empirical``)
and road-edge aligned, i.e. what the pipeline's stitching step sees):

* **Track starts/ends inside the section** (more than 50 m from either end) per 25 m bin; a seam
  candidate is a bin with at least 5 such events and more than 5x the median interior bin.
* **Lateral jumps:** ``|delta d| > 0.3 m`` between consecutive 10 Hz samples (> 3 m/s lateral; the
  lateral provider noise is about 3.7 cm) per 25 m bin.
* **Longitudinal spikes:** ``|a| > 4 m/s^2`` from the 0.5 s central second difference of ``pos_lon``
  per 25 m bin.
* **Broken trajectories:** the library's cascaded stitching (default stages) on the projected tracks;
  every join is checked for plausibility: (i) kinematic gates -- same class, speed difference
  across the gap <= 2.5 m/s (means of the last/first second), lateral difference <= 0.75 m, mean
  speed over the gap within 3 m/s of both fragment speeds -- and (ii) unambiguity: exactly one
  fragment head (the chosen one) within 12 s after the tail passes the gates. A fixed gap limit is not
  used: the recordings of campaign 1b have a blind zone of about 200 m in direction 1 (7-11 s).

The join plausibility here is descriptive only (it judges joins with the same kind of criteria
they are found by). The decision on stitching uses ``stitch_eval.py`` (artificial gaps in real
tracks, precision >= 0.95), whose zones come from the seam bins written here.

Writes ``<out>/results/seams.csv`` (per bin), ``seam_joins.csv`` (per join) and
``seams_summary.md``.
"""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import RESULTS, config_from, to_markdown
from recordings import load_recording, recordings

BIN = 25.0
EDGE = 50.0


def rms_tolerance() -> float:
    path = RESULTS / "refline_choice.json"
    return json.loads(path.read_text())["rms_tolerance_m"] if path.exists() else 0.75


def fragment_ends(p: pd.DataFrame) -> pd.DataFrame:
    """Per original track: class, first/last time, position and the mean speed (m/s) of its first/last second."""
    g = p.sort_values("datum").groupby("orig_id")
    out = g.agg(cls=("class", "first"), t0=("datum", "first"), t1=("datum", "last"), s0=("pos_lon", "first"),
                s1=("pos_lon", "last"), d0=("pos_lat", "first"), d1=("pos_lat", "last"))  # fmt: skip
    first = p[p["datum"] <= p["orig_id"].map(out["t0"]) + pd.Timedelta(seconds=1)]
    last = p[p["datum"] >= p["orig_id"].map(out["t1"]) - pd.Timedelta(seconds=1)]
    out["v0"] = first.groupby("orig_id")["speed"].mean() / 3.6
    out["v1"] = last.groupby("orig_id")["speed"].mean() / 3.6
    return out


def gates(tail, heads: pd.DataFrame) -> pd.Series:
    """Kinematic gates between one tail fragment and candidate heads."""
    gap = (heads["t0"] - tail["t1"]).dt.total_seconds()
    v_gap = (heads["s0"] - tail["s1"]) / gap.where(gap > 0)
    gap_ok = (gap <= 0) | (((v_gap - tail["v1"]).abs() <= 3) & ((v_gap - heads["v0"]).abs() <= 3))
    return (
        (heads["cls"] == tail["cls"])
        & ((heads["v0"] - tail["v1"]).abs() <= 2.5)
        & ((heads["d0"] - tail["d1"]).abs() <= 0.75)
        & gap_ok
    )


def joins_of(stitched: pd.DataFrame, ends: pd.DataFrame) -> list:
    """Consecutive fragment pairs of every stitched vehicle with the plausibility measures."""
    rows = []
    for new_id, g in stitched.groupby("id"):
        if g["orig_id"].nunique() < 2:
            continue
        frags = [f.sort_values("datum") for _, f in g.groupby("orig_id")]
        frags.sort(key=lambda f: f["datum"].iloc[0])
        for a, b in zip(frags[:-1], frags[1:]):
            gap = (b["datum"].iloc[0] - a["datum"].iloc[-1]).total_seconds()
            va = a[a["datum"] >= a["datum"].iloc[-1] - pd.Timedelta(seconds=1)]["speed"].mean() / 3.6
            vb = b[b["datum"] <= b["datum"].iloc[0] + pd.Timedelta(seconds=1)]["speed"].mean() / 3.6
            ds = b["pos_lon"].iloc[0] - a["pos_lon"].iloc[-1]
            v_gap = ds / gap if gap > 0 else np.nan
            row = {"id": new_id, "id_a": a["orig_id"].iloc[0], "id_b": b["orig_id"].iloc[0],
                   "s_join_m": float((a["pos_lon"].iloc[-1] + b["pos_lon"].iloc[0]) / 2), "gap_s": gap,
                   "ds_m": float(ds), "dd_m": float(abs(b["pos_lat"].iloc[0] - a["pos_lat"].iloc[-1])),
                   "dv_mps": float(abs(vb - va)), "v_gap_mps": float(v_gap) if np.isfinite(v_gap) else np.nan,
                   "same_class": a["class"].iloc[0] == b["class"].iloc[0]}  # fmt: skip
            tail = ends.loc[row["id_a"]]
            window = ends[
                (ends["t0"] > tail["t1"] - pd.Timedelta(seconds=1))
                & (ends["t0"] <= tail["t1"] + pd.Timedelta(seconds=12))
            ]  # noqa: E501
            window = window[window.index != row["id_a"]]
            ok = gates(tail, window)
            row["gates_ok"] = bool(ok.get(row["id_b"], False))
            row["candidates"] = int(ok.sum())
            row["plausible"] = row["gates_ok"] and row["candidates"] == 1
            rows.append(row)
    return rows


def analyse(args) -> tuple:
    key, tol = args
    warnings.filterwarnings("ignore")
    import trajlab
    from trajlab.processing.stitching import cascaded_stitching

    raw = load_recording(key)
    refs = trajlab.estimate_ref_lines(raw, rms_tolerance_m=tol)
    bins_out, joins_out, summary = [], [], []
    for sign, ref in zip((1, -1), refs):
        if ref is None:
            continue
        direction = "pos" if sign > 0 else "neg"
        sub = raw[raw["orientation"] == sign]
        cfg = config_from({
            "perspective": {"correction": "class_offset_empirical"}, "stitching": {"enabled": False},
            "kinematics": {"enabled": False, "method": "savgol"}, "lanes": {"enabled": False},
            "lane_change": {"enabled": False}, "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
        })  # fmt: skip
        p = trajlab.run_pipeline(sub.assign(speed=sub["vel"]), ref, cfg)  # projected, corrected, aligned
        p = pd.DataFrame(p.drop(columns="geometry", errors="ignore")).sort_values(["id", "datum"])
        p["speed"] = p["vel"]
        length = float(ref.length)
        edges = np.arange(0.0, length + BIN, BIN)
        centre = edges[:-1] + BIN / 2
        interior = (centre > EDGE) & (centre < length - EDGE)
        ends = p.groupby("id")["pos_lon"].agg(["first", "last"])
        inside = lambda v: v[(v > EDGE) & (v < length - EDGE)]  # noqa: E731
        n_start = np.histogram(inside(ends["first"]), edges)[0]
        n_end = np.histogram(inside(ends["last"]), edges)[0]
        g = p.groupby("id")
        dt = g["datum"].diff().dt.total_seconds()
        dd = g["pos_lat"].diff().abs()
        jump = p.loc[(dd > 0.3) & (dt < 0.15), "pos_lon"]
        s5 = g["pos_lon"]  # 0.5 s central second difference (5 samples at 10 Hz); 0.1 s amplifies the 2-4 cm noise
        a = (s5.shift(-5) - 2 * p["pos_lon"] + s5.shift(5)) / 0.25
        spike = p.loc[a.abs() > 4.0, "pos_lon"]
        b = pd.DataFrame({"recording": key, "direction": direction, "s_m": centre, "interior": interior,
                          "starts": n_start, "ends": n_end, "lat_jumps": np.histogram(jump, edges)[0],
                          "lon_spikes": np.histogram(spike, edges)[0],
                          "points": np.histogram(p["pos_lon"], edges)[0]})  # fmt: skip
        se = b["starts"] + b["ends"]
        med = np.median(se[interior]) if interior.any() else 0.0
        b["seam_candidate"] = interior & (se >= 5) & (se > 5 * max(med, 0.5))
        bins_out.append(b)
        p["orig_id"] = p["id"]
        stitched = cascaded_stitching(p)
        j = pd.DataFrame(joins_of(stitched, fragment_ends(p)))
        if len(j):
            j.insert(0, "recording", key)
            j.insert(1, "direction", direction)
            joins_out.append(j)
        summary.append({"recording": key, "direction": direction, "tracks": int(p["id"].nunique()),
                        "start_inside": int(n_start.sum()), "end_inside": int(n_end.sum()),
                        "seam_bins": ", ".join(f"{s:.0f}" for s in b.loc[b["seam_candidate"], "s_m"]),
                        "lat_jumps": int(len(jump)), "lon_spikes": int(len(spike)),
                        "joins": int(len(j)), "plausible": int(j["plausible"].sum()) if len(j) else 0})  # fmt: skip
    print(key, "done", flush=True)
    return bins_out, joins_out, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    tol = rms_tolerance()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        res = list(pool.map(analyse, [(k, tol) for k in recordings()]))
    bins = pd.concat([b for r in res for b in r[0]], ignore_index=True)
    joins = pd.concat([j for r in res for j in r[1]], ignore_index=True) if any(r[1] for r in res) else pd.DataFrame()
    summ = pd.DataFrame([s for r in res for s in r[2]])
    bins.to_csv(RESULTS / "seams.csv", index=False)
    joins.to_csv(RESULTS / "seam_joins.csv", index=False)
    summ["campaign"] = summ["recording"].str.rsplit("_", n=1).str[0]
    camp = summ.groupby("campaign")[
        ["tracks", "start_inside", "end_inside", "lat_jumps", "lon_spikes", "joins", "plausible"]
    ].sum()  # noqa: E501
    camp["plausible_share"] = camp["plausible"] / camp["joins"].where(camp["joins"] > 0)
    lines = ["# Camera seams and broken trajectories", "", f"Reference-line tolerance {tol} m, 10 Hz input.", "",
             "## Per campaign", "", to_markdown(camp, "{:.3g}"), "",
             "Joins of the default cascade; plausible = kinematic gates met and unambiguous (descriptive; the "
             "decision uses stitch_eval).", "",
             "## Per recording and direction", "", to_markdown(summ.drop(columns="campaign").set_index(["recording", "direction"]), "{:.3g}"), ""]  # noqa: E501  # fmt: skip
    if len(joins):
        bad = joins[~joins["plausible"]]
        lines += ["## Implausible joins: failed criteria", "",
                  f"- gates failed: {int((~bad['gates_ok']).sum())} (class differs {int((~bad['same_class']).sum())}, "
                  f"dv > 2.5 m/s {int((bad['dv_mps'] > 2.5).sum())}, dd > 0.75 m {int((bad['dd_m'] > 0.75).sum())}); "
                  f"ambiguous (> 1 candidate): {int((bad['gates_ok'] & (bad['candidates'] > 1)).sum())}", ""]  # noqa: E501  # fmt: skip
    (RESULTS / "seams_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
