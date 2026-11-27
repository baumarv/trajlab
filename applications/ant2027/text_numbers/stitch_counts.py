# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Stitching on our data — tracks, joins, and where the joins happen.

Per recording and direction the paper chain runs up to the stitching step (projection, per-view offset with the
robust reading, alignment, stitching with the stages of ``stitch_choice.json``; kinematics, lanes and later steps off)
with the provider id carried along as ``id_provider``. A stitched vehicle with k provider fragments has k − 1 joins;
the join position is the mean of the end of one fragment and the start of the next (``pos_lon``). A join is "at a
camera hand-over" if it lies within ±50 m of a seam boundary of the direction (``seam_boundaries_m`` of the
perspective step, detected from the track starts/ends and lateral jumps).

Writes ``<out>/results/stitch_counts.csv`` (per direction) for ``text_facts.py``.
"""

# ruff: noqa: E501
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, config_from  # noqa: E402
from method_compare import base_config, merge  # noqa: E402
from recordings import CAMPAIGN_LABELS, load_recording, recordings  # noqa: E402

CAMPAIGNS = CAMPAIGN_LABELS
SEAM_TOL_M = 50.0


def run(args):
    key, info = args
    warnings.filterwarnings("ignore")
    import trajlab

    rows = []
    raw = load_recording(key)
    refs = trajlab.estimate_ref_lines(raw)
    for sign, ref in zip((1, -1), refs):
        if ref is None:
            continue
        direction = "pos" if sign > 0 else "neg"
        sub = raw[raw["orientation"] == sign].copy()
        sub["id_provider"] = sub["id"].to_numpy()
        base = base_config(info["site"], direction, info["campaign"])
        cfg = merge(base, {"perspective": {"correction": "class_offset_empirical_view", "view_robust_reading": True},
                           "kinematics": {"enabled": False}, "lanes": {"enabled": False}, "lane_change": {"enabled": False},
                           "surroundings": {"enabled": False}, "resampling": {"rate_hz": None}})  # fmt: skip
        out = trajlab.run_pipeline(sub, ref, config_from(cfg))
        meta = trajlab.run_metadata(out)
        seams = np.asarray((meta.get("perspective") or {}).get("seam_boundaries_m") or [], dtype=float)
        stitched = bool(cfg.get("stitching", {}).get("enabled", False))
        o = pd.DataFrame(out[["id", "id_provider", "datum", "pos_lon"]]).sort_values(["id", "datum"])
        frag = (
            o.groupby(["id", "id_provider"])
            .agg(t0=("datum", "min"), t1=("datum", "max"), s0=("pos_lon", "first"), s1=("pos_lon", "last"))
            .reset_index()
        )
        frag = frag.sort_values(["id", "t0"])
        joins = []
        for vid, g in frag.groupby("id"):
            if len(g) < 2:
                continue
            for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
                s = 0.5 * (a["s1"] + b["s0"])
                joins.append({"id": vid, "s": s, "gap_s": (b["t0"] - a["t1"]).total_seconds(),
                              "at_seam": bool(len(seams) and np.min(np.abs(seams - s)) <= SEAM_TOL_M)})  # fmt: skip
        j = pd.DataFrame(joins)
        rows.append({"recording": key, "campaign": CAMPAIGNS[info["campaign"]], "direction": direction, "stitching_enabled": stitched,
                     "provider_tracks": int(o["id_provider"].nunique()), "vehicles": int(o["id"].nunique()), "joins": len(j),
                     "vehicles_with_join": int(j["id"].nunique()) if len(j) else 0, "joins_at_seam": int(j["at_seam"].sum()) if len(j) else 0,
                     "seams": len(seams), "median_gap_s": float(j["gap_s"].median()) if len(j) else np.nan})  # fmt: skip
    print(key, "done", flush=True)
    return rows


def main():
    recs = recordings()
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows = [r for part in pool.map(run, list(recs.items())) for r in part]
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "stitch_counts.csv", index=False)
    print(t.groupby("campaign")[["provider_tracks", "vehicles", "joins", "vehicles_with_join", "joins_at_seam"]].sum())
    print(json.dumps(t.groupby("campaign")["stitching_enabled"].all().to_dict()))


if __name__ == "__main__":
    main()
