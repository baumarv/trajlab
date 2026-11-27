# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Balance of the provider fragments inside the section in campaign 1b.

``seams.py`` counts 1078 provider tracks that start and 1141 that end inside the section (more than 50 m from either
end). Question: how many of these starts/ends does the stitching of the paper chain join, and how many
stay open?

Per recording and direction the paper chain runs up to the stitching step (as ``stitch_counts.py``: projection,
per-view offset with the robust reading, alignment, stitching with the stages of ``stitch_choice.json``), with the provider
id carried along. Per provider fragment: ``start_inside`` / ``end_inside`` with the definition of ``seams.py``, ``joined_before``
(another fragment of the same stitched vehicle precedes it) and ``joined_after``. An interior start is *joined* if it
has a predecessor, and *open* otherwise; the same applies to interior ends with a successor. Locations are labelled
"hand-over" if they lie within ±50 m of a seam boundary of the direction (``seam_boundaries_m``).

Writes ``<out>/results/provider_fragments.md`` (aggregates); the per-fragment table stays local in
``<cache>/p17/fragments.csv`` (no data excerpts in the repo).
"""

# ruff: noqa: E501
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CACHE_ROOT, RESULTS, config_from, to_markdown  # noqa: E402
from method_compare import base_config, merge  # noqa: E402
from recordings import load_recording, recordings  # noqa: E402

EDGE = 50.0  # as seams.py
# ANT_FRAGMENTS_PERSPECTIVE=empirical: stitching input with the constant offset per direction (as seams / stitch_eval) for the comparison
EMPIRICAL = os.environ.get("ANT_FRAGMENTS_PERSPECTIVE") == "empirical"
PERSPECTIVE = (
    {"correction": "class_offset_empirical"}
    if EMPIRICAL
    else {"correction": "class_offset_empirical_view", "view_robust_reading": True}
)
SUFFIX = "_empirical" if EMPIRICAL else ""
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
        cfg = merge(base_config(info["site"], direction, info["campaign"]),
                    {"perspective": PERSPECTIVE,
                     "kinematics": {"enabled": False}, "lanes": {"enabled": False}, "lane_change": {"enabled": False},
                     "surroundings": {"enabled": False}, "resampling": {"rate_hz": None}})  # fmt: skip
        out = trajlab.run_pipeline(sub, ref, config_from(cfg))
        seams = np.asarray(
            (trajlab.run_metadata(out).get("perspective") or {}).get("seam_boundaries_m") or [], dtype=float
        )
        length = float(ref.length)
        o = pd.DataFrame(out[["id", "id_provider", "datum", "pos_lon", "class"]]).sort_values(["id", "datum"])
        f = o.groupby(["id", "id_provider"]).agg(t0=("datum", "min"), t1=("datum", "max"), s0=("pos_lon", "first"),
                                                  s1=("pos_lon", "last"), cls=("class", "first")).reset_index()  # fmt: skip
        f = f.sort_values(["id", "t0"]).reset_index(drop=True)
        rank = f.groupby("id").cumcount()
        size = f.groupby("id")["id_provider"].transform("size")
        f["joined_before"] = rank > 0
        f["joined_after"] = rank < size - 1
        f["start_inside"] = (f["s0"] > EDGE) & (f["s0"] < length - EDGE)
        f["end_inside"] = (f["s1"] > EDGE) & (f["s1"] < length - EDGE)
        near = lambda s: np.array([bool(len(seams)) and np.min(np.abs(seams - x)) <= SEAM_TOL_M for x in s])  # noqa: E731
        f["start_at_seam"] = near(f["s0"].to_numpy())
        f["end_at_seam"] = near(f["s1"].to_numpy())
        f["gap_before_s"] = (f["t0"] - f.groupby("id")["t1"].shift()).dt.total_seconds()
        f.insert(0, "direction", direction)
        f.insert(0, "recording", key)
        f["length_m"] = length
        rows.append(f)
    print(key, "done", flush=True)
    return pd.concat(rows) if rows else pd.DataFrame()


def balance(f: pd.DataFrame) -> dict:
    s, e = f[f["start_inside"]], f[f["end_inside"]]
    return {"fragments": len(f), "vehicles": f[["recording", "direction", "id"]].drop_duplicates().shape[0],
            "joins": int(f["joined_before"].sum()),
            "start_inside": len(s), "start_joined": int(s["joined_before"].sum()), "start_open": int((~s["joined_before"]).sum()),
            "end_inside": len(e), "end_joined": int(e["joined_after"].sum()), "end_open": int((~e["joined_after"]).sum()),
            "start_open_at_seam": int((~s["joined_before"] & s["start_at_seam"]).sum()),
            "end_open_at_seam": int((~e["joined_after"] & e["end_at_seam"]).sum()),
            "joins_both_inside": int((f["joined_before"] & f["start_inside"]).sum())}  # fmt: skip


def main():
    recs = {k: v for k, v in recordings().items() if v["campaign"] == "site1b"}
    with ProcessPoolExecutor(max_workers=min(16, len(recs))) as pool:
        f = pd.concat(list(pool.map(run, list(recs.items()))), ignore_index=True)
    (CACHE_ROOT / "p17").mkdir(parents=True, exist_ok=True)
    f.to_csv(CACHE_ROOT / "p17" / f"fragments{SUFFIX}.csv", index=False)
    tot = balance(f)
    per = pd.DataFrame({k: balance(g) for k, g in f.groupby(["recording", "direction"])}).T
    per = per[(per["start_inside"] > 0) | (per["end_inside"] > 0)]
    by_dir = pd.DataFrame({k: balance(g) for k, g in f.groupby("direction")}).T
    lines = [f"# Provider fragments inside the section, Site 1, campaign 1b ({'constant offset per direction, submitted-evaluation input' if EMPIRICAL else 'paper-chain input'})", "",
             f"Inside = more than {EDGE:.0f} m from either end of the section (as seams.py). Hand-over = within ±{SEAM_TOL_M:.0f} m of a seam boundary.", "",
             to_markdown(pd.DataFrame([tot], index=["Site 1, campaign 1b"])), "", "## Per direction", "", to_markdown(by_dir), "",
             "## Per recording and direction (with interior starts or ends)", "", to_markdown(per), ""]  # fmt: skip
    (RESULTS / f"provider_fragments{SUFFIX}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
