# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""HMM variants V1 / V2 on our 44 directions (labels for Table 2).

Same chain as the cache of ``assignment_runs.py`` (``method_compare.base_config``: Savitzky-Golay, stitching of ``stitch_choice.json``,
restricted GMM, 10 Hz grid),
settings ``nocorr`` (no correction) and ``view`` (per-view offset; the estimate of the ``assignment_runs.py`` run is reused via
``view_boundaries_m`` / ``view_offsets_m``, so the positions are identical to the cached ``view`` frame). Variants:
V1 = HMM without conflict resolution, V2 = HMM with damped conflict resolution (conflict episodes shorter than 1 s stay unresolved,
the loser is held off the lane for at least 2 s). V0 (``lane_L5``) and point-wise (``lane_L2``) are in the cache of
``assignment_runs.py``; V3 (V2 + the HMM ignores auxiliary-lane zones shorter than 50 m) equals V2 on our data, because no
site has auxiliary-lane zones.

Writes ``<cache>/p16/ours/<tag>_<setting>.parquet`` with ``id``, ``datum``, ``lane_V1``, ``lane_V2``,
``lane_V2nc`` (V2 before the conflict resolution) — merged into the analysis by ``direction_measures.py`` (switch ``ANT_HMM_VARIANTS=1``).
"""

# ruff: noqa: E501
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import pandas as pd  # noqa: E402

from common import CACHE_ROOT, config_from  # noqa: E402
from method_compare import base_config, merge  # noqa: E402
from recordings import load_recording, recordings  # noqa: E402

RUNS = CACHE_ROOT / "p10"
OUT = CACHE_ROOT / "p16" / "ours"
LANES = {"gmm_model": "restricted", "assignment_method": "hmm", "keep_unresolved_lane": True}
VARIANTS = {"V1": {"resolve_conflicts": False}, "V2": {"hmm": {"conflict_damping": True}}}


def run(args):
    key, info = args
    warnings.filterwarnings("ignore")
    import trajlab

    msgs = []
    try:
        raw = load_recording(key)
        refs = trajlab.estimate_ref_lines(raw)
        for sign, ref in zip((1, -1), refs):
            if ref is None:
                continue
            direction = "pos" if sign > 0 else "neg"
            tag = f"{key}_{direction}"
            sub = raw[raw["orientation"] == sign]
            base = base_config(info["site"], direction, info["campaign"])
            for setting in ("nocorr", "view", "corr"):
                path = OUT / f"{tag}_{setting}.parquet"
                if path.exists():
                    continue
                persp = {"correction": "none"}
                if setting == "corr":
                    meta = json.loads((RUNS / f"{tag}_meta.json").read_text(encoding="utf-8"))
                    persp = {
                        "correction": "class_offset_empirical",
                        **({"offset_m": meta["offset_m"]} if meta.get("offset_m") else {}),
                    }
                if setting == "view":
                    vm = json.loads((RUNS / f"{tag}_view_meta.json").read_text(encoding="utf-8"))
                    persp = {"correction": "class_offset_empirical_view", "view_boundaries_m": vm["view_boundaries_m"],
                             "view_offsets_m": vm["offset_view_m"]}  # fmt: skip
                frame = None
                for v, extra in VARIANTS.items():
                    lanes = {**LANES, **{k: x for k, x in extra.items() if k != "hmm"}}
                    if "hmm" in extra:
                        lanes["hmm"] = extra["hmm"]
                    out = trajlab.run_pipeline(
                        sub, ref, config_from(merge(base, {"perspective": persp, "lanes": lanes}))
                    )
                    cols = {"lane_fixed": f"lane_{v}"}
                    if v == "V2":
                        cols["lane_fixed_unresolved"] = "lane_V2nc"
                    part = pd.DataFrame(out[["id", "datum", *cols]]).rename(columns=cols)
                    frame = part if frame is None else frame.merge(part, on=["id", "datum"], how="outer")
                frame.attrs = {}
                OUT.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(path)
                msgs.append(f"{tag} {setting} done")
    except Exception:  # noqa: BLE001
        msgs.append(f"{key} FAILED {traceback.format_exc()[-800:]}")
    return msgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=22)
    args = parser.parse_args()
    recs = recordings()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run, (k, recs[k])) for k in recs]
        for f in as_completed(futs):
            for m in f.result():
                print(m, flush=True)


if __name__ == "__main__":
    main()
