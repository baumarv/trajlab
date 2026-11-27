# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Run time of the Montanino & Punzo reconstruction per track.

1. ``--capture``: per recording and direction, the input of the M&P step of the paper chain (projected,
   per-view HGV offset, aligned, stitched; the Savitzky-Golay kinematics of the capture run are not used)
   is stored as ``<cache>/p12/mp_input/<tag>.parquet`` (``id``, ``datum``, ``pos_lon``, ``class``).
2. Default: every track of every direction is reconstructed alone with ``reconstruct_track`` (default
   M&P parameters), timed, and described: samples, SLSQP calls, window attempts, Step 3 counters, and input
   features (largest jump between samples, largest time gap, standstill share, duration). Tracks are
   aborted after ``--max-calls`` SLSQP calls (recorded as ``aborted``).

Writes ``<out>/results/mp_runtime_tracks.csv`` and ``mp_runtime.md``.
"""

# ruff: noqa: E501  (report strings and tables)
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CACHE_ROOT, RESULTS, config_from, to_markdown  # noqa: E402
from method_compare import base_config, merge  # noqa: E402
from recordings import load_recording, recordings  # noqa: E402

CACHE = CACHE_ROOT / "p12" / "mp_input"


class Aborted(Exception):
    pass


def capture(args):
    key, info = args
    warnings.filterwarnings("ignore")
    import trajlab

    try:
        raw = load_recording(key)
        refs = trajlab.estimate_ref_lines(raw)
        for sign, ref in zip((1, -1), refs):
            if ref is None:
                continue
            direction = "pos" if sign > 0 else "neg"
            tag = f"{key}_{direction}"
            if (CACHE / f"{tag}.parquet").exists():
                continue
            base = base_config(info["site"], direction, info["campaign"])
            cfg = config_from(merge(base, {"perspective": {"correction": "class_offset_empirical_view"},
                                                            "lanes": {"enabled": False}, "lane_change": {"enabled": False}}))  # fmt: skip
            res = trajlab.run_pipeline_detailed(raw[raw["orientation"] == sign], ref, cfg, keep_intermediates=True)
            inter = res.intermediates
            src = inter.get("imputation", inter.get("stitching"))
            CACHE.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(src[["id", "datum", "pos_lon", "class"]]).to_parquet(CACHE / f"{tag}.parquet")
        print(key, "captured", flush=True)
    except Exception:
        print(key, "FAILED", traceback.format_exc(), flush=True)


def time_direction(args):
    path, max_calls = args
    warnings.filterwarnings("ignore")
    import trajlab.processing.kinematics.montanino_punzo as K

    mp = config_from({}).kinematics.mp
    calls = {"slsqp": 0, "find": 0}
    # originals saved once per worker process: the pool reuses workers, and patching a patched function would
    # chain the counters of earlier directions (they then hit max_calls at the first call)
    orig_min = getattr(K, "_orig_minimize", K.minimize)
    orig_find = getattr(K, "_orig_find", K.mp_find_reconstruction_window)
    K._orig_minimize, K._orig_find = orig_min, orig_find

    def counted_min(*a, **k):
        calls["slsqp"] += 1
        if calls["slsqp"] > max_calls:
            raise Aborted()
        return orig_min(*a, **k)

    def counted_find(*a, **k):
        calls["find"] += 1
        return orig_find(*a, **k)

    K.minimize, K.mp_find_reconstruction_window = counted_min, counted_find
    df = pd.read_parquet(path).sort_values(["id", "datum"])
    tag = os.path.basename(path)[:-8]
    rows = []
    for vid, g in df.groupby("id", sort=False):
        t_ns = g["datum"].values.astype("datetime64[ns]").astype(np.int64)
        x = g["pos_lon"].to_numpy(dtype=float)
        dt = np.diff(t_ns) / 1e9
        dx = np.diff(x)
        v = np.divide(dx, dt, out=np.zeros_like(dx), where=dt > 0)
        calls.update(slsqp=0, find=0)
        t0 = time.perf_counter()
        status, counters = "ok", {}
        try:
            res = K.reconstruct_track(t_ns, x, mp, vehicle_id=vid)
            counters = res.counters if res is not None else {}
            if res is None:
                status = "short"
        except Aborted:
            status = "aborted"
        wall = time.perf_counter() - t0
        rows.append({"direction": tag, "id": vid, "class": g["class"].iloc[0], "samples": len(g),
                     "duration_s": (t_ns[-1] - t_ns[0]) / 1e9, "wall_s": wall, "status": status,
                     "slsqp_calls": calls["slsqp"], "window_searches": calls["find"], **counters,
                     "max_jump_m": float(np.abs(dx).max()) if len(dx) else 0.0,
                     "max_gap_s": float(dt.max()) if len(dt) else 0.0,
                     "min_speed_mps": float(v.min()) if len(v) else np.nan,
                     "share_slow": float((np.abs(v) < 1.0).mean()) if len(v) else np.nan,
                     "share_backwards": float((v < -0.5).mean()) if len(v) else np.nan,
                     "duplicate_times": int((dt <= 0).sum())})  # fmt: skip
    print(tag, "timed", len(rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--max-calls", type=int, default=20000)
    parser.add_argument("--tag", default="", help="suffix of the result files (e.g. _after for the fixed code)")
    args = parser.parse_args()
    if args.capture:
        recs = recordings()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(capture, list(recs.items())))
        return
    paths = sorted(str(p) for p in CACHE.glob("*.parquet"))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        res = list(pool.map(time_direction, [(p, args.max_calls) for p in paths]))
    t = pd.DataFrame([r for rs in res for r in rs])
    t.to_csv(RESULTS / f"mp_runtime_tracks{args.tag}.csv", index=False)
    report(t, args.tag)


def report(t: pd.DataFrame, tag: str = ""):
    t = t[t["status"] != "short"].copy()
    t["s_per_sample"] = t["wall_s"] / t["samples"]
    med = t["s_per_sample"].median()
    d = t.groupby("direction").agg(tracks=("id", "size"), wall_s=("wall_s", "sum"), veh_min=("duration_s", lambda x: x.sum() / 60),
                                   aborted=("status", lambda x: (x == "aborted").sum()), slsqp=("slsqp_calls", "sum"))  # fmt: skip
    d["s_per_vehicle_min"] = d["wall_s"] / d["veh_min"]
    slow = t.sort_values("wall_s", ascending=False).head(20)
    cols = ["direction", "id", "class", "samples", "duration_s", "wall_s", "status", "slsqp_calls", "window_searches", "windows",
            "windows_failed", "max_jump_m", "max_gap_s", "min_speed_mps", "share_slow", "share_backwards", "duplicate_times"]  # fmt: skip
    lines = ["# M&P run time per track (default parameters, paper-chain input)", "",
             f"{len(t)} tracks, {t['wall_s'].sum() / 3600:.2f} h in total; median {1e3 * med:.3f} ms per sample; "
             f"tracks > 10x the median per sample: {int((t['s_per_sample'] > 10 * med).sum())}; aborted (> max SLSQP calls): "
             f"{int((t['status'] == 'aborted').sum())}.", "",
             "## Per direction (s per vehicle-minute)", "", to_markdown(d.sort_values("s_per_vehicle_min", ascending=False), "{:.3g}"), "",
             f"Median direction: {d['s_per_vehicle_min'].median():.3g} s per vehicle-minute; max / median: "
             f"{d['s_per_vehicle_min'].max() / d['s_per_vehicle_min'].median():.1f}.", "",
             "## Slowest 20 tracks", "", to_markdown(slow[cols].set_index(["direction", "id"]), "{:.3g}"), ""]  # fmt: skip
    (RESULTS / f"mp_runtime{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
