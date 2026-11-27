# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 5 variants and the robust reading of the per-view offset against lane ground truth.

Variants: point-wise GMM (``lane``, Step 4 only), heuristic (reference only), V0 = frozen HMM, V1 = HMM
without conflict resolution, V2 = HMM with damped conflict resolution (t_min 1 s, t_hold 2 s), V3 = V2 + HMM ignores
auxiliary-lane zones < 50 m. Corrections: ``none`` and ``class_offset_empirical_view`` (frozen reading rule), plus
``view_robust`` (robust reading rule) for V3 and point-wise when ``--robust`` is given. Optional sensitivity of V2
(``--sensitivity``: t_min, t_hold × 0.5 / × 2).

Data: exiD (first recording of every location, both directions; lanelets mapped to lanes by their lateral order per 10 m bin), NGSIM I-80 0400 and US-101 0750
(provider lanes, auxiliary-lane zones from the reader; not true ground truth: they derive from the same lateral positions), highD (20 recordings drawn with
seed 0, both directions; ``laneId``). Paper-chain settings otherwise: restricted GMM, M&P kinematics with the track-end
cut (2 s), 10 Hz output, no stitching (complete tracks).

Metrics: sample accuracy, lane-change precision / recall / F1 (1 s tolerance), median |Δt| of the matched lane-change
times, flicker per vkm, lane changes per vkm (estimate and ground truth). One JSON line per run in
``<cache>/p16/gt_runs.jsonl`` (resumable); summary ``<out>/results/groundtruth.md`` / ``.csv``.
"""

# ruff: noqa: E501
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from trajlab import env as tl_env

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CACHE_ROOT, RESULTS, config_from, to_markdown  # noqa: E402

# dataset locations from the environment (formerly a local, untracked JSON file); TRAJLAB_EXID_DIR may name the exiD root or
# its data folder
PATHS = {k: tl_env.get(k, "") or "" for k in ("TRAJLAB_EXID_DIR", "TRAJLAB_NGSIM_DIR", "TRAJLAB_HIGHD_ZIP")}


def _exid_root() -> str:
    p = Path(PATHS["TRAJLAB_EXID_DIR"])
    return str(p if (p / "data").is_dir() else p.parent)


CACHE = CACHE_ROOT / "p16"
RUNS = CACHE / "gt_runs.jsonl"
#: order of the runs in the outputs (independent of the order in which the workers finish)
RUN_KEY = ["dataset", "case", "correction", "variant"]
N = Path(PATHS["TRAJLAB_NGSIM_DIR"])
NGSIM = {"NGSIM I-80 0400": N / "i-80/data/0400pm-0415pm/trajectories-0400-0415.txt",
         "NGSIM US-101 0750": N / "us-101/data/0750am-0805am/trajectories-0750am-0805am.txt"}  # fmt: skip
HMM_BASE = {"assignment_method": "hmm"}
VARIANTS = {
    "point-wise": ({"lane_change": {"enabled": False}}, "lane"),
    "heuristic": ({"lanes": {"assignment_method": "heuristic"}}, "lane_fixed"),
    "V0": ({"lanes": HMM_BASE}, "lane_fixed"),
    "V1": ({"lanes": {**HMM_BASE, "resolve_conflicts": False}}, "lane_fixed"),
    "V2": ({"lanes": {**HMM_BASE, "hmm": {"conflict_damping": True}}}, "lane_fixed"),
    "V3": ({"lanes": {**HMM_BASE, "hmm": {"conflict_damping": True, "min_aux_zone_m": 50.0}}}, "lane_fixed"),
}
SENS = {
    "V2 t_min x0.5": {"conflict_damping": True, "conflict_min_duration_sec": 0.5},
    "V2 t_min x2": {"conflict_damping": True, "conflict_min_duration_sec": 2.0},
    "V2 t_hold x0.5": {"conflict_damping": True, "conflict_hold_sec": 1.0},
    "V2 t_hold x2": {"conflict_damping": True, "conflict_hold_sec": 4.0},
}
CORR = {"none": {"correction": "none"}, "per view": {"correction": "class_offset_empirical_view"},
        "per view, robust": {"correction": "class_offset_empirical_view", "view_robust_reading": True, "view_max_abs_delta_m": 2.0}}  # fmt: skip


def highd_sample(n=20, seed=0) -> list:
    return sorted(np.random.default_rng(seed).choice(np.arange(1, 61), size=n, replace=False).tolist())


def load_case(case):
    os.environ["TRAJLAB_EXID_DIR"] = _exid_root()
    from trajlab.io import readers as readers
    from trajlab.io import readers as ds

    kind, key = case
    if kind == "exid":
        rec, direction = key
        c = ds.exid_evaluation_case(rec, direction)
        if c["mapping"].excluded:
            return None
        return {"gdf": c["gdf"], "ref": c["ref_line"], "site": c["config"]["lanes"], "mapping": c["mapping"]}
    if kind == "ngsim":
        g = readers.read_ngsim(NGSIM[key])
        return {
            "gdf": g,
            "ref": None,
            "site": {"n_main_lanes": g.attrs["n_lanes"], "auxiliary_lane_zones": g.attrs["auxiliary_lane_zones"]},
        }
    rec, direction = key
    g = readers.read_highd(rec, PATHS["TRAJLAB_HIGHD_ZIP"], direction)
    return {"gdf": g, "ref": None, "site": {"n_main_lanes": g.attrs["n_lanes"]}}


def case_name(case):
    kind, key = case
    if kind == "exid":
        return f"exiD {key[0]:02d} {'pos' if key[1] > 0 else 'neg'}"
    if kind == "ngsim":
        return key
    return f"highD {key[0]:02d} dir {key[1]}"


def evaluate(out, gt, col):
    from trajlab.analysis.quality.lane_metrics import (
        consistency_metrics,
        evaluate_lanes,
        label_transitions,
        match_events,
    )

    m = evaluate_lanes(out, gt, est_col=col)
    keys = out[["id", "datum"]].merge(gt[["id", "datum"]], on=["id", "datum"])
    e = out.merge(keys, on=["id", "datum"])
    g = gt.merge(keys, on=["id", "datum"]).merge(out[["id", "datum", "pos_lon"]], on=["id", "datum"])
    mt = match_events(label_transitions(e, col), label_transitions(g, "lane_gt"), 1.0)
    gtc = consistency_metrics(g, "lane_gt")
    row = {k: v for k, v in m.items() if np.isscalar(v)}
    row["lc_median_abs_dt_s"] = float(mt["matched"]["dt_s"].abs().median()) if mt["tp"] else np.nan
    row["gt_transitions_per_vehicle_km"] = gtc["transitions_per_vehicle_km"]
    return row


def run_case(task):
    case, jobs = task
    warnings.filterwarnings("ignore")
    import trajlab
    from trajlab.io import readers as ds

    rows = []
    try:
        c = load_case(case)
    except Exception as e:  # noqa: BLE001
        return [{"case": case_name(case), "error": f"load: {type(e).__name__}: {e}"}]
    if c is None:
        return [{"case": case_name(case), "error": "excluded by the lanelet mapping"}]
    for corr, vname, extra_hmm in jobs:
        extra, col = VARIANTS.get(vname, (None, "lane_fixed"))
        if extra is None:  # sensitivity variant
            extra = {"lanes": {**HMM_BASE, "hmm": extra_hmm}}
        lanes = {"gmm_model": "restricted", **c["site"], **extra.get("lanes", {})}
        d = {"perspective": CORR[corr], "kinematics": {"mp": {"trim_track_ends_sec": 2.0}}, "stitching": {"enabled": False},
             "lanes": lanes, **{k: v for k, v in extra.items() if k != "lanes"}}  # fmt: skip
        t0 = time.time()
        rec = {"case": case_name(case), "dataset": case[0], "correction": corr, "variant": vname}
        try:
            out = trajlab.run_pipeline(c["gdf"], c["ref"], config_from(d))
            gt = ds.exid_ground_truth(out, c["mapping"]) if case[0] == "exid" else out[["id", "datum", "lane_gt"]]
            rec.update(evaluate(out, gt, col))
            persp = trajlab.run_metadata(out, {}).get("perspective") or {}
            rec["offset_view_m"] = persp.get("offset_view_m")
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["runtime_s"] = round(time.time() - t0, 1)
        rows.append(rec)
    return rows


def summary(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["accuracy"].notna()] if "accuracy" in df else df.iloc[0:0]
    w = ok["n_rows"].astype(float)
    g = ok.assign(aw=ok["accuracy"] * w, rows=w).groupby(["dataset", "correction", "variant"])
    s = g.agg(cases=("case", "nunique"), rows=("rows", "sum"), aw=("aw", "sum"), lc_true=("lc_true", "sum"), lc_est=("lc_est", "sum"),
              lc_precision=("lc_precision", "mean"), lc_recall=("lc_recall", "mean"), lc_f1=("lc_f1", "mean"),
              median_abs_dt_s=("lc_median_abs_dt_s", "median"), flicker_per_vkm=("flicker_per_vehicle_km", "mean"),
              lc_per_vkm=("transitions_per_vehicle_km", "mean"), gt_lc_per_vkm=("gt_transitions_per_vehicle_km", "mean"))  # fmt: skip
    s.insert(2, "accuracy", s.pop("aw") / s["rows"])
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--datasets", default="exid,ngsim,highd")
    parser.add_argument("--robust", action="store_true", help="robust reading rule for point-wise and V3")
    parser.add_argument("--sensitivity", action="store_true", help="V2 sensitivity on exiD")
    parser.add_argument("--report", action="store_true", help="summarise the cached runs only")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if not args.report:
        os.environ["TRAJLAB_EXID_DIR"] = _exid_root()
        from trajlab.io import readers as ds

        cases = []
        if "exid" in args.datasets:
            recs = ds.exid_recordings()
            cases += [
                ("exid", (int(g["recordingId"].min()), d)) for _, g in recs.groupby("locationId") for d in (1, -1)
            ]
        if "ngsim" in args.datasets:
            cases += [("ngsim", k) for k in NGSIM]
        if "highd" in args.datasets:
            cases += [("highd", (r, d)) for r in highd_sample() for d in (1, 2)]
        done = set()
        if RUNS.exists():
            for line in RUNS.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                done.add((r["case"], r.get("correction"), r.get("variant")))
        tasks = []
        for case in cases:
            jobs = []
            if args.robust:
                jobs = (
                    [("per view, robust", v, None) for v in ("point-wise", "V3")] if case[0] != "ngsim" else []
                )  # top-down only
            elif args.sensitivity:
                jobs = [("none", v, h) for v, h in SENS.items()] if case[0] == "exid" else []
            else:
                jobs = [(c, v, None) for c in ("none", "per view") for v in VARIANTS]
            jobs = [j for j in jobs if (case_name(case), j[0], j[1]) not in done]
            if jobs:
                tasks.append((case, jobs))
        # long NGSIM cases first, split per correction for parallelism
        split = []
        for case, jobs in tasks:
            if case[0] == "ngsim":
                split += [(case, [j]) for j in jobs]
            else:
                split.append((case, jobs))
        split.sort(key=lambda t: t[0][0] != "ngsim")
        print(len(split), "tasks", flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(run_case, t) for t in split]
            for f in as_completed(futs):
                for r in f.result():
                    with open(RUNS, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(r, default=float) + "\n")
                    print(
                        r.get("case"),
                        r.get("correction"),
                        r.get("variant"),
                        "acc",
                        r.get("accuracy"),
                        r.get("error", ""),
                        flush=True,
                    )
    recs = [json.loads(x) for x in RUNS.read_text(encoding="utf-8").splitlines()]
    # the runs are appended in the order the workers finish; a stable sort of the rows and a fixed column order (the
    # keys of the fullest run, then the others in their order of first appearance) make the outputs independent of it
    df = pd.DataFrame(recs).sort_values(RUN_KEY, kind="mergesort", na_position="last")
    fullest = max(df.index, key=lambda i: len(recs[i]))  # first of the fullest runs in the sorted order
    df = df[list(dict.fromkeys([*recs[fullest], *(k for i in df.index for k in recs[i])]))].reset_index(drop=True)
    df.to_csv(RESULTS / "groundtruth_runs.csv", index=False)
    s = summary(df)
    s.to_csv(RESULTS / "groundtruth.csv")
    lines = ["# Step 5 variants against ground truth", "",
             "Per run: `groundtruth_runs.csv`. Accuracy sample-weighted; precision / recall / F1 / flicker / lane changes: mean over "
             "cases; median |Δt| over cases. NGSIM: provider lanes (not true ground truth). highD: 20 recordings (seed 0), both directions.", "",
             to_markdown(s, "{:.4g}"), ""]  # fmt: skip
    err = df[df.get("error", pd.Series(dtype=str)).notna()] if "error" in df else df.iloc[0:0]
    if len(err):
        lines += [
            "Errors / exclusions:",
            "",
            to_markdown(err[["case", "correction", "variant", "error"]].drop_duplicates("case").reset_index(drop=True)),
            "",
        ]
    (RESULTS / "groundtruth.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
