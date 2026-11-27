# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Facts for the text (numbers only; no method changes).

1. Per-view offset iteration (Section 2.3), all views of the paper chain (``<cache>/p9_view`` metadata): passes until
   ``|r| < tol`` (the criterion is checked on all views of a direction together), views stopped at the pass limit,
   final ``|r|`` (last pass, views with their own estimate), fallbacks (too few HGV / car samples → direction-wide
   estimate; ``|δ|`` above the safety limit → direction-wide estimate), and the reading: how often the keep-right check
   decides under the robust reading (two best readings within 10 pp) and how often the chosen reading is not the one
   with ``δ`` closest to 0.
2. Fixed lane widths (L1) in Table 2, both blocks, all columns (``direction_metrics_excl_hmm.csv``, same
   definitions as the other rows via ``table3_variants.table``), and the width sensitivity 3.50 / 3.75 / 4.00 m (lane-1 centre
   at the alignment target 2.0 m; ``ANT_L1_WIDTH`` runs → ``direction_metrics_excl_hmm_w{350,375,400}.csv``).
3. Stitching on our data per campaign (``stitch_counts.csv``), the re-check of the artificial-gap evaluation on
   the paper-chain input (``stitch_eval_view.md``) and the balance of the campaign-1b fragments inside the section
   (``provider_fragments.py``; open ends split by fragment duration < 2 s, local per-fragment tables in ``<cache>/p17``).

Writes ``<out>/results/text_facts.md``.
"""

# ruff: noqa: E501
import json

import numpy as np
import pandas as pd

from common import CACHE_ROOT, RESULTS, to_markdown

CACHE = CACHE_ROOT / "p9_view"
TOL, MAX_ITER, MARGIN = 0.05, 4, 0.10


def views_table() -> pd.DataFrame:
    rows = []
    for path in sorted(CACHE.glob("*_meta.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        p = m.get("perspective") or {}
        hist = p.get("view_residuals_m") or []
        last = hist[-1] if hist else []
        converged = bool(hist) and max(abs(x) for x in last) < TOL
        limited = p.get("limited") or []
        for v, rd in enumerate(p.get("views") or []):
            cands = rd.get("candidates") or []
            ranked = sorted(cands, key=lambda c: c["within_0_5m"], reverse=True)
            gap = ranked[0]["within_0_5m"] - ranked[1]["within_0_5m"] if len(ranked) > 1 else 1.0
            closest0 = min(cands, key=lambda c: abs(c["delta"]))["delta"] if cands else np.nan
            rows.append({"direction": path.name[: -len("_meta.json")], "campaign": m["campaign"], "view": v, "passes": len(hist),
                         "direction_converged": converged, "final_abs_r": abs(last[v]) if v < len(last) else np.nan,
                         "fallback": bool(rd.get("fallback")), "limited": bool(limited[v]) if v < len(limited) else False,
                         "robust_skip": bool(rd.get("robust_skip")), "gap_pp": 100 * gap,
                         "keep_right_decides": (not rd.get("robust_skip")) and not rd.get("fallback"),
                         "chosen": rd.get("chosen_delta"), "top_centre": ranked[0]["delta"] if ranked else np.nan,
                         "closest_to_0": closest0, "changed_reading": bool(rd.get("changed_reading")),
                         "offset_m": (p.get("offset_view_m") or [np.nan])[v] if v < len(p.get("offset_view_m") or []) else np.nan})  # fmt: skip
    t = pd.DataFrame(rows)
    t["chosen_not_closest_to_0"] = (t["chosen"] - t["closest_to_0"]).abs() > 1e-6
    t["keep_right_overrode_centre"] = t["keep_right_decides"] & ((t["chosen"] - t["top_centre"]).abs() > 1e-6)
    return t


def fixed_widths() -> list:
    import table3_variants as T

    T.VARIANTS = [("L1", "fixed widths 3.75 m"), ("L2", "point-wise GMM"), ("V2", "HMM (V3)")]
    m = pd.read_csv(RESULTS / "direction_metrics_excl_hmm.csv")
    t = T.table(m)
    lines = ["## 2 Fixed lane widths (L1) in Table 3", "",
             "Same definitions and data as Table 3 (44 directions, exclusions); point-wise GMM and HMM (V3) repeated for reference "
             "(frozen values). L1: nearest centre of lanes of fixed width, lane-1 centre at the alignment target (2.0 m from the "
             "aligned right road edge).", "", to_markdown(t, "{:.4g}"), ""]  # fmt: skip
    rows = []
    for w in (350, 375, 400):
        f = RESULTS / f"direction_metrics_excl_hmm_w{w}.csv"
        if not f.exists():
            continue
        T.VARIANTS = [("L1", f"fixed widths {w / 100:.2f} m")]
        tw = T.table(pd.read_csv(f))
        for (block, _, state), r in tw.iterrows():
            if state != "all":
                continue
            ref = t.loc[(block, "point-wise GMM", "all")]
            rows.append({"block": block, "width_m": w / 100, "unexpl. leader ch./vkm": r["unexpl. leader ch./vkm"],
                         "flicker/vkm": r["flicker/vkm"], "in-lane overtakings/100 vkm": r["in-lane overtakings/100 vkm"],
                         "factor vs point-wise GMM": r["unexpl. leader ch./vkm"] / ref["unexpl. leader ch./vkm"],
                         "factor vs HMM (V3)": r["unexpl. leader ch./vkm"] / t.loc[(block, "HMM (V3)", "all")]["unexpl. leader ch./vkm"]})  # fmt: skip
    if rows:
        s = pd.DataFrame(rows).set_index(["block", "width_m"])
        pv = s.xs("offset per camera view", level="block")["factor vs point-wise GMM"]
        lines += ["### Width sensitivity (all traffic)", "", to_markdown(s, "{:.4g}"), "",
                  f"Per view, the estimated geometry (point-wise GMM) has {pv.min():.1f}–{pv.max():.1f} times fewer unexplained leader "
                  f"changes than fixed widths over 3.50–4.00 m (3.75 m: {pv.get(3.75, np.nan):.1f}×); the six-fold reduction "
                  + ("does not depend on the chosen width." if pv.min() >= 5 else "depends on the chosen width; state the range."), ""]  # fmt: skip
    return lines


def fragments() -> list:
    """Campaign 1b: interior fragment starts/ends joined vs open, open ends split by fragment duration (< 2 s)."""
    out = ["## 3a Site 1, campaign 1b: fragment ends inside the section", "",
           "Inside = more than 50 m from either end (as seams.py). Per provider fragment: joined at its start (a predecessor in the "
           "same stitched vehicle) / at its end (a successor). Short = fragment duration < 2 s.", ""]  # fmt: skip
    rows = []
    for suffix, label in (
        ("", "paper-chain input (per-view offset, robust reading)"),
        ("_empirical", "submitted-evaluation input (constant offset per direction)"),
    ):
        f = CACHE_ROOT / "p17" / f"fragments{suffix}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, parse_dates=["t0", "t1"])
        d["short"] = (d["t1"] - d["t0"]).dt.total_seconds() < 2.0
        s, e = d[d["start_inside"]], d[d["end_inside"]]
        so, eo = s[~s["joined_before"]], e[~e["joined_after"]]
        rows.append({"input": label, "provider fragments": len(d), "joins": int(d["joined_before"].sum()),
                     "starts inside": len(s), "starts joined": int(s["joined_before"].sum()), "starts open": len(so),
                     "open starts < 2 s": int(so["short"].sum()), "ends inside": len(e), "ends joined": int(e["joined_after"].sum()),
                     "ends open": len(eo), "open ends < 2 s": int(eo["short"].sum()),
                     "open starts at hand-over": int(so["start_at_seam"].sum()) if not suffix else "n/a",
                     "open ends at hand-over": int(eo["end_at_seam"].sum()) if not suffix else "n/a",
                     "HGV joins": int((d["joined_before"] & d["cls"].isin(["Heavy Vehicle", "Truck", "Bus"])).sum()),
                     "open ends site1b_r02 dir1": int(((eo["recording"] == "site1b_r02") & (eo["direction"] == "pos")).sum())})  # fmt: skip
    if rows:
        out += [to_markdown(pd.DataFrame(rows).set_index("input").T), "",
                "(n/a: the constant-offset mode stores no seam boundaries.) The open fragments are long (median about 700–900 m) "
                "and spread over the section; 213 open ends lie at the site1b_r02 dir1 hand-over, the rest in small numbers per direction "
                "(provider track ends/starts without a matching partner within the gates). On the paper-chain input the stitching joins "
                "120 fewer HGV fragment pairs at the site1b_r02 dir1 hand-over than on the submitted-evaluation input (68 vs 188 HGV joins there; cars "
                "unchanged); the artificial-gap test does not show this because its cut tracks carry the same view offset on both "
                "sides.", ""]  # fmt: skip
    out += ["**The 1 330 of the submitted evaluation.** `stitch_eval.py` counts `real_joins` per zone and seed as the joins among the uncut "
            "provider tracks of the evaluated recording direction (all of them, not only those crossing the zone; the cut tracks "
            "excluded) and the summary sums them over the 6 zones and the 5 test seeds. Every seed re-stitches the same real "
            "fragments, so each real join is counted once per seed (five times); 1 330 / 5 = 266 per run, of which 244 at the site1b_r02 hand-over. It is not a "
            "count of joins on the data and cannot be compared with the 1 078 / 1 141 fragment ends. Corrected wording: "
            "'real hand-over joins per evaluation run 130 → 266 (sum over 5 seeds 651 → 1 330)'. On the paper-chain input the same "
            "count is 740 (148 per run, 127 at site1b_r02); the joins on the full data are in the table above. (Zones of the current "
            "`seams.csv`; with the submitted zones, `--zones submitted`: 650 → 1 329 and 739.)", ""]  # fmt: skip
    return out


def chosen_rows(name: str) -> list:
    """Header and the row of the chosen cascade (``late_tight_ungated_short``) of a ``stitch_eval`` summary."""
    path = RESULTS / name
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    keep = ("| late_tight_ungated_short", "| variant", "|---")
    return [ln for ln in text.splitlines() if ln.startswith(keep)][:3]


def main():
    lines = ["# Facts for the text", ""]
    t = views_table()
    own = t[~t["fallback"]]
    d = t.drop_duplicates("direction")
    n_lim = int(((d["passes"] >= MAX_ITER) & ~d["direction_converged"]).sum())
    lines += ["## 1 Iteration of the per-view offset (paper chain, all views)", "",
              f"Views: {len(t)} in {t['direction'].nunique()} directions (pass limit {MAX_ITER}, criterion |r| < {TOL} m on all views of a direction).", "",
              f"- Passes per direction: {d['passes'].value_counts().sort_index().to_dict()} (passes → directions); directions that stopped at the pass limit "
              f"without reaching the criterion: {n_lim}.",
              f"- Final |r| of the views with their own estimate ({len(own)}): median {own['final_abs_r'].median():.3f} m, maximum {own['final_abs_r'].max():.3f} m; "
              f"views with |r| ≥ {TOL} m: {int((own['final_abs_r'] >= TOL).sum())}.",
              f"- Fallback to the direction-wide estimate for too few samples (< 300 HGV or < 1 000 car samples): {int(t['fallback'].sum())} views; "
              f"for |δ| above the 5 m safety limit: {int(t['limited'].sum())} views. Without convergence the code keeps the last estimate (no fallback, no "
              "removal of the correction); a direction without any HGV estimate gets the direction-wide value, which is 0 if that is undefined.",
              f"- Reading (robust rule): the centre criterion separates the two best readings by ≥ 10 pp in {int(t['robust_skip'].sum())} views; the keep-right "
              f"check decides in {int(t['keep_right_decides'].sum())} views (two readings within 10 pp), and overrides the best centre reading in "
              f"{int(t['keep_right_overrode_centre'].sum())} of them.",
              f"- The chosen reading is not the one with δ closest to 0 in {int(t['chosen_not_closest_to_0'].sum())} of {len(t)} views "
              f"({int((t['chosen_not_closest_to_0'] & (t['campaign'] == 'site1b')).sum())} in campaign 1b).", "",
              to_markdown(t.groupby("campaign").agg(views=("view", "size"), fallback=("fallback", "sum"), limited=("limited", "sum"),
                                                    keep_right_decides=("keep_right_decides", "sum"), not_closest_to_0=("chosen_not_closest_to_0", "sum"),
                                                    median_final_abs_r=("final_abs_r", "median"), max_final_abs_r=("final_abs_r", "max"))), ""]  # fmt: skip
    t.to_csv(RESULTS / "view_iterations.csv", index=False)
    lines += fixed_widths()
    s = pd.read_csv(RESULTS / "stitch_counts.csv")
    g = s.groupby("campaign").agg(provider_tracks=("provider_tracks", "sum"), vehicles=("vehicles", "sum"), joins=("joins", "sum"),
                                  vehicles_with_join=("vehicles_with_join", "sum"), joins_at_seam=("joins_at_seam", "sum"),
                                  directions_with_seams=("seams", lambda x: int((x > 0).sum())), directions=("seams", "size"))  # fmt: skip
    g["share_vehicles_with_join_%"] = 100 * g["vehicles_with_join"] / g["vehicles"]
    g["share_joins_at_seam_%"] = 100 * g["joins_at_seam"] / g["joins"].replace(0, np.nan)
    ev_v3, ev_test = chosen_rows("stitch_eval_view.md"), chosen_rows("stitch_eval_test.md")
    lines += fragments()
    lines += ["## 3 Stitching on our data (paper-chain input; joins within ±50 m of a seam boundary count as hand-over joins)", "",
              to_markdown(g, "{:.4g}"), "",
              "Artificial-gap evaluation re-checked on the paper-chain input (per-view offset, robust reading; test seeds 11–15; chosen cascade; "
              "zones of the current `seams.csv`):", "", *(ev_v3 or ["(pending)"]), "",
              "Submitted evaluation (constant offset input, same seeds and zones):", "", *(ev_test or ["(pending)"]), "",
              "Submitted numbers (zones of `seams.py` at 37f6c30, `--zones submitted`): precision 0.995, recall 0.951; "
              "paper-chain re-check 0.995 / 0.948.", "",
              "Stitching was not needed in campaigns 1a and 2 (one camera view per direction): no provider track starts or ends "
              "inside the section and the stitching makes no join there (0 of 11 954 tracks).", ""]  # fmt: skip
    (RESULTS / "text_facts.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
