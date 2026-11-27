# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Runs of the evaluation chain: every lane assignment level with and without HGV correction, cached.

Per recording and direction, on the chain of ``method_compare.py`` (10 Hz global grid, Savitzky-Golay kinematics,
stitching with the stages of ``stitch_choice.json``, restricted GMM; ``method_compare.base_config``) and per correction setting (``class_offset_empirical``
with the offset estimated once by the heuristic run, or none), one frame with the labels of all
levels on the same rows:

==================  ===============================================================
``lane_L1``         fixed widths of 3.75 m from the aligned right road edge
``lane_L2``         point-wise restricted GMM (Step 4, ``lane``)
``lane_L4``         heuristic Step 5 (``lane_fixed``)
``lane_L4nc``       heuristic without conflict resolution (``lane_fixed_unresolved``)
``lane_L5``         HMM Step 5
``lane_L5nc``       HMM without feasibility re-decoding
==================  ===============================================================

plus ``pos_lat`` (after correction where applied), the uncorrected ``pos_lat_raw``-free aligned
position of the uncorrected run, speed, length, class and the heuristic detector flags. Lane-change
events of the heuristic (Step (iii) detections) are stored separately. Cache: ``<cache>/p10``.
"""

# ruff: noqa: E501  (long config literals)
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

from common import CACHE_ROOT, config_from  # noqa: E402
from method_compare import base_config, fixed_width_labels, merge  # noqa: E402
from recordings import load_recording, recordings  # noqa: E402

CACHE = CACHE_ROOT / "p10"
SETTINGS = ("view",) if os.environ.get("ANT_RUN_SETTINGS") == "view" else ("corr", "nocorr")  # workers inherit the env
KEEP = ["id", "datum", "class", "length", "pos_lon", "pos_lat", "speed"]


def run_setting(sub, ref, base: dict, corrected, offset):
    """One correction setting: the three runs (GMM only, heuristic, HMM) merged on (id, datum).

    ``corrected``: True (``class_offset_empirical``), False (none) or ``"view"``
    (``class_offset_empirical_view``; the estimate of the heuristic run is reused).
    """
    import trajlab

    persp = {"correction": "none"}
    if corrected == "view":
        persp = {"correction": "class_offset_empirical_view"}
    elif corrected:
        persp = {"correction": "class_offset_empirical", **({"offset_m": offset} if offset else {})}
    lanes = {"gmm_model": "restricted", "keep_unresolved_lane": True}
    res = trajlab.run_pipeline_detailed(
        sub, ref, config_from(merge(base, {"perspective": persp, "lanes": {**lanes, "assignment_method": "heuristic"}})),
    )  # fmt: skip
    heur, ev_h = res.tracks, res.events
    meta = trajlab.run_metadata(heur)
    if corrected == "view":
        pm = meta.get("perspective") or {}
        offset = {k: pm.get(k) for k in ("view_boundaries_m", "offset_view_m", "seam_boundaries_m", "views", "offset_m",
                                         "band_profile", "limited")}  # fmt: skip
        persp = {"correction": "class_offset_empirical_view", "view_boundaries_m": pm["view_boundaries_m"],
                 "view_offsets_m": pm["offset_view_m"]}  # fmt: skip
    elif corrected and not offset:
        offset = (meta.get("perspective") or {}).get("offset_m") or None
        if offset:
            persp = {"correction": "class_offset_empirical", "offset_m": offset}
    hmm = trajlab.run_pipeline(
        sub, ref, config_from(merge(base, {"perspective": persp, "lanes": {**lanes, "assignment_method": "hmm"}}))
    )  # fmt: skip
    gmm = trajlab.run_pipeline(
        sub, ref, config_from(merge(base, {"perspective": persp, "lanes": lanes, "lane_change": {"enabled": False}}))
    )  # fmt: skip
    key = ["id", "datum"]
    out = heur[KEEP + ["lane_fixed", "lane_fixed_unresolved", "is_changing_lane", "is_lateral_excursion"]].rename(
        columns={"lane_fixed": "lane_L4", "lane_fixed_unresolved": "lane_L4nc"}
    )
    out = out.merge(hmm[key + ["lane_fixed", "lane_fixed_unresolved"]].rename(
        columns={"lane_fixed": "lane_L5", "lane_fixed_unresolved": "lane_L5nc"}), on=key, how="left")  # fmt: skip
    out = out.merge(gmm[key + ["lane"]].rename(columns={"lane": "lane_L2"}), on=key, how="left")
    n_lanes = base.get("lanes", {}).get("n_main_lanes", 3)
    out["lane_L1"] = fixed_width_labels(out, n_lanes, 3.75)
    out = pd.DataFrame(out)
    out.attrs = {}
    ev = pd.DataFrame(ev_h if ev_h is not None else [])
    ev.attrs = {}
    return out, ev, offset, float(heur["pos_lon"].max())


def run(args):
    key, info = args
    warnings.filterwarnings("ignore")
    import trajlab

    CACHE.mkdir(parents=True, exist_ok=True)
    done = CACHE / (key + (".done" if SETTINGS == ("corr", "nocorr") else "_view.done"))
    if done.exists():
        return key
    try:
        raw = load_recording(key)
        refs = trajlab.estimate_ref_lines(raw)
        for sign, ref in zip((1, -1), refs):
            if ref is None:
                continue
            direction = "pos" if sign > 0 else "neg"
            sub = raw[raw["orientation"] == sign]
            base = base_config(info["site"], direction, info["campaign"])
            tag = f"{key}_{direction}"
            if SETTINGS == ("view",):
                out, ev, est, _ = run_setting(sub, ref, base, "view", None)
                out.to_parquet(CACHE / f"{tag}_view.parquet")
                ev.to_parquet(CACHE / f"{tag}_view_events.parquet")
                (CACHE / f"{tag}_view_meta.json").write_text(json.dumps(est, default=str), encoding="utf-8")
                continue
            offset = None
            meta = {"recording": key, "site": info["site"], "campaign": info["campaign"], "direction": direction}
            for corrected in (True, False):
                out, ev, offset_used, length = run_setting(sub, ref, base, corrected, offset)
                if corrected:
                    offset = offset_used
                    meta["offset_m"] = offset
                meta["length_m"] = length
                s = "corr" if corrected else "nocorr"
                out.to_parquet(CACHE / f"{tag}_{s}.parquet")
                ev.to_parquet(CACHE / f"{tag}_{s}_events.parquet")
            (CACHE / f"{tag}_meta.json").write_text(json.dumps(meta, default=str), encoding="utf-8")
        done.write_text("ok", encoding="utf-8")
        print(key, "done", flush=True)
    except Exception:
        print(key, "FAILED", traceback.format_exc(), flush=True)
    return key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--view", action="store_true", help="only the per-view correction")
    args = parser.parse_args()
    if args.view:
        global SETTINGS
        SETTINGS = ("view",)
        os.environ["ANT_RUN_SETTINGS"] = "view"
    recs = recordings()
    keys = args.only or list(recs)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, [(k, recs[k]) for k in keys]))


if __name__ == "__main__":
    main()
