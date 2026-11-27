# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Per-view HGV offsets on our data with the frozen and the robust reading rule, 44 directions.

Light runs (chain of ``method_compare.base_config``, as the cache of ``assignment_runs.py``; Savitzky-Golay, no lanes/Step 5/surroundings):
only the perspective step matters. Robust reading without the |delta| limit (our camera set-up is not top-down
enough: offsets up to 4.8 m are real). Every view whose offset changes by more than 0.05 m is listed with its
candidates (centre criterion and lane-1 share) to check whether the change is supported by the centre criterion.

Writes ``<out>/results/view_offset_reading.md`` / ``.csv``.
"""

# ruff: noqa: E501
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

from common import RESULTS, config_from, to_markdown  # noqa: E402
from method_compare import base_config, merge  # noqa: E402
from recordings import load_recording, recordings  # noqa: E402

LIGHT = {"lanes": {"enabled": False}, "lane_change": {"enabled": False}, "surroundings": {"enabled": False}}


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
        base = base_config(info["site"], direction, info["campaign"])
        res = {}
        for name, extra in (("frozen", {}), ("robust", {"view_robust_reading": True})):
            cfg = config_from(
                merge(merge(base, LIGHT), {"perspective": {"correction": "class_offset_empirical_view", **extra}})
            )
            out = trajlab.run_pipeline(raw[raw["orientation"] == sign], ref, cfg)
            res[name] = trajlab.run_metadata(out).get("perspective") or {}
        f, r = res["frozen"], res["robust"]
        for v, (df_, dr_) in enumerate(zip(f.get("offset_view_m", []), r.get("offset_view_m", []))):
            rv = (r.get("views") or [{}] * (v + 1))[v] if v < len(r.get("views") or []) else {}
            rows.append({"recording": key, "direction": direction, "view": v, "bounds_same": f.get("view_boundaries_m") == r.get("view_boundaries_m"),
                         "delta_frozen": round(df_, 3), "delta_robust": round(dr_, 3), "changed": abs(df_ - dr_) > 0.05,
                         "robust_skip": rv.get("robust_skip"),
                         "candidates": [(round(c["delta"], 2), round(c["within_0_5m"], 3), round(c["lane1_share"], 2)) for c in rv.get("candidates", [])]})  # fmt: skip
    print(key, "done", flush=True)
    return rows


def main():
    recs = recordings()
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows = [r for part in pool.map(run, list(recs.items())) for r in part]
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "view_offset_reading.csv", index=False)
    ch = t[t["changed"]]
    lines = ["# Frozen vs. robust reading of the per-view offset on our data (44 directions)", "",
             f"Views: {len(t)}; changed (> 0.05 m): {len(ch)}; boundaries identical in all directions: {bool(t['bounds_same'].all())}; "
             f"keep-right check skipped by the robust rule in {int(t['robust_skip'].fillna(False).sum())} views.", "",
             "Changed views (candidates: delta, share within ±0.5 m of a car centre, lane-1 share):", "",
             to_markdown(ch.set_index(["recording", "direction", "view"])) if len(ch) else "none", ""]  # fmt: skip
    (RESULTS / "view_offset_reading.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
