# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reference-line RMS tolerance and edge freeze, decided on all drone recordings.

Stage 1 (tolerance): for ``rms_tolerance_m`` in {0.5, 0.75, 1.0}, every recording and direction is
projected onto its reference line; in 10 m bins (without the first and last 20 m) the 5 % and 95 %
lateral quantiles (the two road edges, as in the alignment step) are computed. Wander = max over both
edges of ``|bin quantile - its overall median|``. The first rule considered (largest tolerance with wander
<= 0.5 m everywhere) cannot be met: wander grows with the tolerance and stays above 0.5 m even at
0.1 m, while tolerances below the scatter of the binned vehicle positions make the spline zigzag
(kinks of up to 12 deg between 1 m segments on site1b_r02 dir2 at 0.5 m) and every projected
trajectory jumps there. Rule used: the **smallest** tolerance whose reference lines are smooth
on every recording and direction (max turn between consecutive segments <= 1 deg); the wander is
reported. The median of all traffic (``max_wander_traffic_m``) moves with the lane-usage mix.

Stage 2 (edge freeze): with that tolerance, ``alignment.edge_freeze_m`` in {0, 50, 100}; lane-change
events per 50 m bin in the first and last 100 m vs. the median interior density. Rule: the smallest
value for which the edge density is at most 2x the interior median on every recording and
direction. (Savitzky-Golay longitudinal kinematics and native rate here for speed; lane changes
depend on the lateral position only.)

Writes ``<out>/results/refline_tolerance.csv``, ``edge_freeze.csv`` and ``refline_summary.md``.
"""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import RESULTS, config_from, to_markdown
from recordings import recordings, load_recording

TOLERANCES = (0.5, 0.6, 0.7, 0.75, 0.85, 1.0)
FREEZES = (0.0, 50.0, 100.0)


def wander(args) -> list:
    (key,) = args
    warnings.filterwarnings("ignore")
    import trajlab

    raw = load_recording(key)
    rows = []
    for tol in TOLERANCES:
        refs = trajlab.estimate_ref_lines(raw, rms_tolerance_m=tol)
        for sign, ref in zip((1, -1), refs):
            if ref is None:
                continue
            sub = raw[raw["orientation"] == sign]
            c = np.asarray(ref.coords)
            ang = np.degrees(np.arctan2(*np.diff(c, axis=0).T[::-1]))
            turn = np.abs((np.diff(ang) + 180) % 360 - 180)
            proj = pd.DataFrame(trajlab.processing.project_onto_centerline(sub, ref)).sort_values(["id", "datum"])
            jumps = float((proj.groupby("id")["pos_lat"].diff().abs() > 0.3).mean())
            s, d = proj["pos_lon"].to_numpy(), proj["pos_lat"].to_numpy()
            keep = (s > 20) & (s < ref.length - 20)
            grp = pd.Series(d[keep]).groupby((s[keep] // 10).astype(int))
            med = grp.median()
            dev = np.concatenate([np.abs(q - np.median(q)) for q in (grp.quantile(0.05), grp.quantile(0.95))])
            rows.append({"recording": key, "direction": "pos" if sign > 0 else "neg", "rms_tolerance_m": tol,
                         "max_wander_m": float(np.max(dev)), "p95_wander_m": float(np.percentile(dev, 95)),
                         "max_wander_traffic_m": float(np.max(np.abs(med - np.median(d[keep])))),
                         "max_turn_deg": float(turn.max()), "kinks_over_5deg": int((turn > 5).sum()),
                         "lat_jump_share": jumps,
                         "length_m": round(ref.length, 1)})  # fmt: skip
    print(key, "tolerance done", flush=True)
    return rows


def edge_density(args) -> list:
    key, tol, n_lanes = args
    warnings.filterwarnings("ignore")
    import trajlab

    raw = load_recording(key)
    refs = trajlab.estimate_ref_lines(raw, rms_tolerance_m=tol)
    rows = []
    for sign, ref in zip((1, -1), refs):
        if ref is None:
            continue
        sub = raw[raw["orientation"] == sign]
        for freeze in FREEZES:
            cfg = config_from({
                "alignment": {"edge_freeze_m": freeze}, "kinematics": {"method": "savgol"},
                "lanes": {"n_main_lanes": n_lanes}, "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
            })  # fmt: skip
            res = trajlab.run_pipeline_detailed(sub, ref, cfg)
            out, ev = res.tracks, res.events
            lc = ev[ev["event_type"] == "lane_change"] if len(ev) else ev
            pos = out.set_index(["id", "datum"])["pos_lon"]
            t_cross = pd.to_datetime(lc["time_cross"]) if len(lc) else pd.Series(dtype="datetime64[ns]")
            s_cross = (
                np.array([pos.get((i, t), np.nan) for i, t in zip(lc["id"], t_cross)]) if len(lc) else np.array([])
            )
            s_cross = s_cross[np.isfinite(s_cross)]
            length = float(out["pos_lon"].max())
            bins = np.arange(0, length + 50, 50)
            counts, _ = np.histogram(s_cross, bins=bins)
            centres = bins[:-1] + 25
            edge = (centres < 100) | (centres > length - 100)
            interior = np.median(counts[~edge]) if (~edge).any() else np.nan
            rows.append({"recording": key, "direction": "pos" if sign > 0 else "neg", "edge_freeze_m": freeze,
                         "lane_changes": int(len(s_cross)), "interior_median_per_bin": float(interior),
                         "edge_max_per_bin": float(counts[edge].max()) if edge.any() else np.nan,
                         "ratio": float(counts[edge].max() / max(interior, 0.5)) if edge.any() else np.nan})  # fmt: skip  # noqa: E501
    print(key, "edge freeze done", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--stage", choices=("tolerance", "freeze", "both"), default="both")
    args = parser.parse_args()
    keys = list(recordings())
    lines = ["# Reference-line tolerance and edge freeze", ""]
    chosen_tol = 0.75
    if args.stage in ("tolerance", "both"):
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            tol = pd.DataFrame([r for rs in pool.map(wander, [(k,) for k in keys]) for r in rs])
        tol.to_csv(RESULTS / "refline_tolerance.csv", index=False)
        turn = tol.groupby("rms_tolerance_m")["max_turn_deg"].max()
        ok = [t for t in TOLERANCES if turn.get(t, np.inf) <= 1.0]
        chosen_tol = min(ok) if ok else max(TOLERANCES)
        wander_ok = [t for t in TOLERANCES if tol[tol["rms_tolerance_m"] == t]["max_wander_m"].max() <= 0.5]
        cols = ["max_wander_m", "p95_wander_m", "max_turn_deg", "kinks_over_5deg", "lat_jump_share"]
        lines += ["## Tolerance", "", to_markdown(tol.groupby("rms_tolerance_m")[cols].agg(["max", "median"]), "{:.3g}"),  # noqa: E501
                  "", f"Alternative rule (largest with max edge wander <= 0.5 m everywhere): met by {wander_ok or 'none'}.",
                  f"Rule used: smallest tolerance with max turn <= 1 deg everywhere -> **{chosen_tol} m**", ""]  # fmt: skip  # noqa: E501
    else:
        chosen_tol = json.loads((RESULTS / "refline_choice.json").read_text())["rms_tolerance_m"]
    if args.stage in ("freeze", "both"):
        lanes = {k: v["n_main_lanes"] for k, v in recordings().items()}
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            fr = pd.DataFrame(
                [r for rs in pool.map(edge_density, [(k, chosen_tol, lanes[k]) for k in keys]) for r in rs]
            )
        fr.to_csv(RESULTS / "edge_freeze.csv", index=False)
        worst = fr.groupby("edge_freeze_m")["ratio"].max()
        ok = [f for f in FREEZES if worst.get(f, np.inf) <= 2.0]
        chosen_freeze = min(ok) if ok else None
        lines += ["## Edge freeze", "", to_markdown(fr.groupby("edge_freeze_m")[["ratio", "lane_changes"]].agg(["max", "median", "sum"]), "{:.3g}"),  # noqa: E501
                  "", f"Rule: smallest freeze with edge density <= 2x interior everywhere -> **{chosen_freeze}**", ""]  # fmt: skip  # noqa: E501
        (RESULTS / "refline_choice.json").write_text(json.dumps({"rms_tolerance_m": chosen_tol, "edge_freeze_m": chosen_freeze,  # noqa: E501
                                                            "freeze_worst_ratio": worst.to_dict()}), encoding="utf-8")  # fmt: skip  # noqa: E501
    else:
        (RESULTS / "refline_choice.json").write_text(json.dumps({"rms_tolerance_m": chosen_tol}), encoding="utf-8")
    (RESULTS / "refline_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
