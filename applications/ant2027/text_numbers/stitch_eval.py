# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Precision and recall of trajectory stitching across camera hand-overs, with artificial gaps.

Real fragments have no ground truth, so continuous tracks that cross a hand-over zone are cut the
way the real fragments look: the tail ends at a real fragment end position, the head starts at a
real fragment start position (both sampled from the recording). The cut tracks get a new ID for the
head and stay in the data together with the real fragments (which compete as candidates). After
stitching, a cut is *correct* if the head directly follows the tail in one vehicle, *wrong* if the
tail is followed by another fragment or the head preceded by another one, *missed* if neither is
linked at the cut (joins elsewhere on the track do not count).

Input: projected, HGV offset corrected and aligned tracks (as the pipeline's stitching step sees them)
of the recordings and directions whose hand-over zone is given in ``ZONES``. Variants: the default
cascade and the default cascade plus a hand-over stage (longer gap, tight speed gates, speed term).

Zones: by default the clusters of seam-candidate bins of the current ``seams.csv`` (``zones_from_scan``);
``--zones submitted`` uses the fixed zones of the submitted numbers (``inputs/zones_submitted.json``), and
``--zones <file>`` any JSON file with ``[[key, sign, lo, hi], ...]`` or ``{"zones": [...]}``.

Writes ``<out>/results/stitch_eval{_tag}.csv`` and ``stitch_eval{_tag}.md``.
"""

import argparse
import json
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import INPUTS, RESULTS, config_from, to_markdown
from recordings import load_recording, recordings

DEFAULT = None  # built-in 4-stage cascade
# ANT_STITCH_PERSPECTIVE=view re-checks with the paper chain input (per-view offset, robust reading); the default uses the
# constant offset per direction, on which the stitching stages were selected
PERSPECTIVE = (
    {"correction": "class_offset_empirical_view", "view_robust_reading": True}
    if __import__("os").environ.get("ANT_STITCH_PERSPECTIVE") == "view"
    else {"correction": "class_offset_empirical"}
)
HANDOVER = {
    "max_gap_sec": 16.0, "base_x_error_m": 3.0, "max_accel_x": 0.5, "max_decel_x": 1.0,
    "base_y_error_m": 0.75, "max_vy_m_per_s": 0.2, "max_len_error_m": 3.0, "y_weight": 4.0,
    "absolute_max_lateral_m": 1.5, "speed_weight": 1.0,
}  # fmt: skip


GATES = {"state_window_sec": 1.0, "max_dv_m_per_s": 3.0, "max_dv_growth_m_per_s2": 0.25}


def proposed_stages() -> list:
    """Default cascade with speed gate, 1 s velocity window and a tight envelope, plus the hand-over stage."""
    from trajlab.processing.stitching import default_stages

    return [{**st, **GATES, "max_accel_x": 0.75, "max_decel_x": 1.0} for st in default_stages()] + [
        {**HANDOVER, **GATES}
    ]


TIGHT = {"max_accel_x": 0.75, "max_decel_x": 1.0}


def late_tight_stages(gate_short: bool = True) -> list:
    """Tight envelope only in the long-gap stages 3-4 (where the wrong joins arise) plus the hand-over stage.

    Stages 1-2 (gaps <= 2 s / 5 s) keep the original envelope; ``gate_short`` adds the speed gate there.
    """
    from trajlab.processing.stitching import default_stages

    st = default_stages()
    short = [{**x, **GATES} if gate_short else dict(x) for x in st[:2]]
    return short + [{**x, **GATES, **TIGHT} for x in st[2:]] + [{**HANDOVER, **GATES}]


def variants() -> dict:
    """Candidate cascades: default, speed gate only, tight envelope everywhere or only for long gaps."""
    from trajlab.processing.stitching import default_stages

    return {
        "default": DEFAULT,
        "gated": [{**st, **GATES} for st in default_stages()],
        "proposed": proposed_stages(),
        "late_tight": late_tight_stages(gate_short=True),
        "late_tight_ungated_short": late_tight_stages(gate_short=False),
    }


def prepared(key: str, sign: int, tol: float) -> pd.DataFrame:
    import trajlab

    raw = load_recording(key)
    refs = trajlab.estimate_ref_lines(raw, rms_tolerance_m=tol)
    ref = refs[0] if sign > 0 else refs[1]
    sub = raw[raw["orientation"] == sign]
    cfg = config_from({
        "perspective": PERSPECTIVE, "stitching": {"enabled": False},
        "kinematics": {"enabled": False}, "lanes": {"enabled": False}, "lane_change": {"enabled": False},
        "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
    })  # fmt: skip
    p = pd.DataFrame(trajlab.run_pipeline(sub.assign(speed=sub["vel"]), ref, cfg))
    return p.drop(columns="geometry", errors="ignore").sort_values(["id", "datum"])


def cut(p: pd.DataFrame, zone: tuple, share: float, seed: int):
    """Cuts ``share`` of the tracks that cross the zone; returns the data and the ground-truth pairs."""
    rng = np.random.default_rng(seed)
    lo, hi = zone
    ends = p.groupby("id")["pos_lon"].agg(["first", "last"])
    tails = ends["last"][(ends["last"] > lo) & (ends["last"] < hi)].to_numpy()
    heads = ends["first"][(ends["first"] > lo) & (ends["first"] < hi)].to_numpy()
    through = ends.index[(ends["first"] < lo - 50) & (ends["last"] > hi + 50)]
    chosen = rng.choice(through, size=int(share * len(through)), replace=False)
    next_id = int(p["id"].max()) + 1
    parts, truth = [p[~p["id"].isin(chosen)]], []
    for vid in chosen:
        g = p[p["id"] == vid]
        for _ in range(20):
            if len(tails) >= 5 and len(heads) >= 5:
                s_a, s_b = rng.choice(tails), rng.choice(heads)
            else:  # control zone without real fragments: uniform cut, 100-250 m gap
                s_a = rng.uniform(lo, hi - 250.0)
                s_b = s_a + rng.uniform(100.0, 250.0)
            if s_b > s_a + 20:
                break
        else:
            parts.append(g)
            continue
        tail, head = g[g["pos_lon"] <= s_a], g[g["pos_lon"] >= s_b].assign(id=next_id)
        if len(tail) < 10 or len(head) < 10:
            parts.append(g)
            continue
        parts += [tail, head]
        gap = (head["datum"].iloc[0] - tail["datum"].iloc[-1]).total_seconds()
        truth.append({"tail": vid, "head": next_id, "gap_s": gap, "cls": g["class"].iloc[0]})
        next_id += 1
    return pd.concat(parts, ignore_index=True), pd.DataFrame(truth)


def evaluate(args) -> list:
    key, sign, zone, tol, share, seeds = args
    warnings.filterwarnings("ignore")
    from trajlab.processing.stitching import cascaded_stitching

    p = prepared(key, sign, tol)
    rows = []
    for seed in seeds:
        data, truth = cut(p, zone, share, seed)
        data = data.assign(orig_id=data["id"], speed=data["vel"])
        for name, stages in variants().items():
            out = cascaded_stitching(data, stages=stages)
            new_id = out.groupby("orig_id")["id"].first()
            t0 = data.groupby("orig_id")["datum"].first()
            order = new_id.to_frame("g").assign(t0=t0).sort_values(["g", "t0"])
            ids, grp = order.index.to_numpy(), order["g"].to_numpy()
            same = grp[1:] == grp[:-1]
            nxt = pd.Series(ids[1:][same], index=ids[:-1][same])  # fragment -> its successor in the same vehicle
            succ = nxt.reindex(truth["tail"]).to_numpy()
            pred = pd.Series(nxt.index, index=nxt.to_numpy()).reindex(truth["head"]).to_numpy()
            correct = succ == truth["head"].to_numpy()
            joined = pd.notna(succ) | pd.notna(pred)
            wrong = joined & ~correct
            real = data.loc[~data["orig_id"].isin(np.r_[truth["tail"], truth["head"]]), "orig_id"].unique()
            rows.append({"recording": key, "direction": "pos" if sign > 0 else "neg", "seed": seed, "variant": name,
                         "cuts": len(truth), "correct": int(correct.sum()), "wrong": int(wrong.sum()),
                         "missed": int((~joined).sum()),
                         "real_joins": int(len(real) - new_id.reindex(real).nunique())})  # fmt: skip
    print(key, sign, "done", flush=True)
    return rows


CONTROL = [("site1a_r01", 1, 300.0, 1400.0), ("site2_r07", -1, 300.0, 1000.0)]


def zones_from_scan(merge_bins: int = 3, min_events: int = 20) -> dict:
    """Hand-over zones: clusters of seam-candidate bins in ``seams.csv`` (+- one bin), plus control zones."""
    bins = pd.read_csv(RESULTS / "seams.csv")
    zones = {}
    for (key, direction), b in bins.groupby(["recording", "direction"]):
        seam = b[b["seam_candidate"]].sort_values("s_m")
        if seam.empty:
            continue
        step = float(np.diff(np.sort(b["s_m"].unique()))[0])
        cluster = (seam["s_m"].diff() > merge_bins * step).cumsum()
        for _, c in seam.groupby(cluster):
            events = int(c["starts"].sum() + c["ends"].sum())
            if events >= min_events:
                lo, hi = c["s_m"].min() - step, c["s_m"].max() + step
                sign = 1 if direction == "pos" else -1
                prev = zones.get((key, sign))
                zones[(key, sign)] = (min(lo, prev[0]), max(hi, prev[1])) if prev else (lo, hi)
    for key, sign, lo, hi in CONTROL:
        zones.setdefault((key, sign), (lo, hi))
    return zones


def zones_from_file(spec: str) -> dict:
    """Zones of ``--zones``: a name (``submitted`` -> ``inputs/zones_submitted.json``) or the path of a JSON file."""
    path = INPUTS / f"zones_{spec}.json"
    if not path.exists():
        path = Path(spec)
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["zones"] if isinstance(data, dict) else data
    return {(k, int(s)): (float(lo), float(hi)) for k, s, lo, hi in rows}


def summary(res: pd.DataFrame, keys: list) -> pd.DataFrame:
    out = res.groupby(keys)[["cuts", "correct", "wrong", "missed", "real_joins"]].sum()
    out["recall"] = out["correct"] / out["cuts"]
    out["precision"] = out["correct"] / (out["correct"] + out["wrong"])
    return out


def select(res: pd.DataFrame, min_precision: float = 0.95) -> str:
    """Selection rule (fixed before the test run): precision >= ``min_precision`` in every zone, then the
    highest pooled recall."""
    per_zone = summary(res, ["zone", "variant"])["precision"].unstack("zone")
    ok = per_zone.index[(per_zone.fillna(1.0) >= min_precision).all(axis=1)]
    pooled = summary(res, ["variant"])
    return str(pooled.loc[ok, "recall"].idxmax())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--share", type=float, default=0.3)
    parser.add_argument(
        "--zones", help="'submitted' (inputs/zones_submitted.json) or a JSON file (default: from seams.csv)"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--only", help="substring of the recording keys (e.g. site1b_r02)")
    parser.add_argument("--tag", default="", help="output suffix")
    parser.add_argument("--decide", help="variant for stitch_choice.json, or 'auto' (selection rule)")
    args = parser.parse_args()
    choice_path = RESULTS / "refline_choice.json"
    tol = json.loads(choice_path.read_text())["rms_tolerance_m"] if choice_path.exists() else 0.75
    zones = zones_from_file(args.zones) if args.zones else zones_from_scan()
    zones = {k: v for k, v in zones.items() if k[0] in recordings() and (not args.only or args.only in k[0])}
    jobs = [(k, s, z, tol, args.share, tuple(args.seeds)) for (k, s), z in zones.items()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        res = pd.DataFrame([r for rs in pool.map(evaluate, jobs) for r in rs])
    tag = f"_{args.tag}" if args.tag else ""
    res.to_csv(RESULTS / f"stitch_eval{tag}.csv", index=False)
    res["campaign"] = res["recording"].str.rsplit("_", n=1).str[0]
    res["zone"] = res["recording"] + " " + res["direction"]
    zone_lines = [
        f"- {k} {'dir1' if sg > 0 else 'dir2'}: {lo:.0f}-{hi:.0f} m" for (k, sg), (lo, hi) in sorted(zones.items())
    ]  # noqa: E501
    lines = ["# Stitching across hand-overs with artificial gaps", "",
             f"{len(zones)} zone(s), {args.share:.0%} of the crossing tracks cut, seeds {args.seeds}, tolerance {tol} m.", "",  # noqa: E501
             "## All zones", "", to_markdown(summary(res, ["variant"]), "{:.3g}"), "",
             "## Per zone", "", to_markdown(summary(res, ["zone", "variant"]), "{:.3g}"), "",
             "## Zones", "", *zone_lines, ""]  # fmt: skip
    (RESULTS / f"stitch_eval{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.decide:
        if args.decide == "auto":
            args.decide = select(res)
            print("selected:", args.decide)
        per = summary(res, ["campaign", "variant"])
        choice = {c: bool(per.loc[(c, args.decide), "precision"] >= 0.95) for c in res["campaign"].unique()}
        payload = {"variant": args.decide, "enable_stitching": choice, "stages": variants()[args.decide]}
        (RESULTS / "stitch_choice.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
