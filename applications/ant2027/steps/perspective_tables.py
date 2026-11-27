# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Leader-change definition, Step 5 recommendation, Tables 2a and 2b.

Input: ``direction_metrics.csv`` from ``direction_measures.py`` (settings ``nocorr``, ``corr`` = constant offset per
direction, ``view`` = offset per camera view; leader changes after the corrected definition: only detected lane
changes, cut-ins/outs and section exits explain a change).

* Leader changes by exemption rule, the share explained only by label changes under the old definition,
  and the ranking of the methods under both definitions.
* Step 5 rule, fixed before the comparison: fewer unexplained leader changes; within 20 % → fewer robust in-lane overtakings in
  campaign 1b; within 20 % → heuristic.
* Table 2a (perspective correction; label-free share of HGV samples within ±0.5 m of a car lane centre)
  and Table 2b (lane assignment, paper chain = per-view offset), LaTeX with ``\\footnotesize``, 4 pt column
  separation; Table 2b with the constant offset for the report only.

Writes ``<out>/results/perspective_leader.md``, ``perspective_step5.md``, ``perspective_table2a.tex``,
``perspective_table2b.tex``, ``perspective_tables.md``.
"""

# ruff: noqa: E501  (report strings and tables)
import json

import numpy as np
import pandas as pd

from common import RESULTS, to_markdown
from recordings import CAMPAIGN_LABELS

OUT_DIR, PREFIX = RESULTS, "perspective_"  # main(metrics, out_dir, prefix) writes elsewhere (paper_tables.py)
CAMPS = list(CAMPAIGN_LABELS.values())
C1B = CAMPAIGN_LABELS["site1b"]  # the congested campaign
LEVELS = [("L1", "Fixed lane widths"), ("L2", "Point-wise GMM"), ("L4", "Heuristic"), ("L5", "HMM")]
SETTINGS = {"nocorr": "no correction", "corr": "constant offset per direction", "view": "offset per camera view"}


def sel(m, setting, method, campaign=None, congested=None):
    r = m[(m["setting"] == setting) & (m["method"] == method)]
    if campaign:
        r = r[r["campaign"] == campaign]
    if congested is not None:
        r = r[r["congested"] == congested]
    return r


def per_vkm(r, col, scale=1.0):
    v = r["vehicle_km"].sum()
    return scale * r[col].sum() / v if v else np.nan


def leader(m) -> list:
    rows = []
    for setting in ("corr", "view"):
        for code, label in LEVELS:
            r = sel(m, setting, code)
            n = r["leader_changes"].sum()
            rows.append({"setting": SETTINGS[setting], "method": label, "leader changes": int(n),
                         **{f"explained: {k}": int(r[f"leader_explained_{k}"].sum()) for k in ("ego", "old", "new", "exit")},
                         "unexplained": int(r["unexplained_leader_changes"].sum()),
                         "unexplained per vkm": per_vkm(r, "unexplained_leader_changes"),
                         "old definition per vkm": per_vkm(r, "unexplained_leader_changes_old_def"),
                         "explained only by label changes (old def.)": int(r["leader_explained_only_by_label_change"].sum()),
                         "share of old-def. explanations from label changes": r["leader_explained_only_by_label_change"].sum() / max(n - r["unexplained_leader_changes_old_def"].sum(), 1)})  # fmt: skip
    t = pd.DataFrame(rows).set_index(["setting", "method"])
    rank = {s: {"new": t.loc[SETTINGS[s]]["unexplained per vkm"].sort_values().index.tolist(),
                "old": t.loc[SETTINGS[s]]["old definition per vkm"].sort_values().index.tolist()} for s in ("corr", "view")}  # fmt: skip
    lines = ["# Unexplained leader changes — definition check", "",
             "Only detected lane changes explain a leader change (heuristic: crossovers before the conflict resolution; "
             "HMM: decoded lane changes before the feasibility re-decoding; fixed widths / point-wise: detector lane changes), "
             "of the vehicle (ego), the old leader (cut-out), the new leader (cut-in), or the old leader leaving the "
             "section (exit), within ±2 s. Old definition: any label change explained.", "",
             to_markdown(t, "{:.3g}"), "",
             "Ranking (fewest unexplained per vkm first):", ""]  # fmt: skip
    for s in ("corr", "view"):
        lines.append(f"- {SETTINGS[s]}: new {' < '.join(rank[s]['new'])}; old {' < '.join(rank[s]['old'])}"
                     + (" (unchanged)" if rank[s]["new"] == rank[s]["old"] else " (**changed**)"))  # fmt: skip
    lines.append("")
    (OUT_DIR / f"{PREFIX}leader.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def step5(m) -> tuple:
    h, k = sel(m, "view", "L4"), sel(m, "view", "L5")
    lh, lk = per_vkm(h, "unexplained_leader_changes"), per_vkm(k, "unexplained_leader_changes")
    oh = per_vkm(sel(m, "view", "L4", C1B), "robust", 100)
    ok = per_vkm(sel(m, "view", "L5", C1B), "robust", 100)

    def within(a, b):
        return abs(a - b) <= 0.2 * max(a, b)

    if not within(lh, lk):
        rec, why = (
            ("heuristic", "fewer unexplained leader changes")
            if lh < lk
            else ("HMM", "fewer unexplained leader changes")
        )
    elif not within(oh, ok):
        rec, why = (
            ("heuristic", "leader changes within 20 %; fewer robust overtakings in campaign 1b")
            if oh < ok
            else ("HMM", "leader changes within 20 %; fewer robust overtakings in campaign 1b")
        )
    else:
        rec, why = "heuristic", "both within 20 %: the simpler method"
    rows = []
    for name, sub in (
        ("all", {}),
        *[(c, {"campaign": c}) for c in CAMPS],
        ("free flow", {"congested": False}),
        ("congested", {"congested": True}),
    ):
        for code, label in (("L4", "heuristic"), ("L5", "HMM")):
            r = sel(m, "view", code, **sub)
            rows.append({"subset": name, "method": label, "unexplained leader changes / vkm": per_vkm(r, "unexplained_leader_changes"),
                         "robust overtakings / 100 vkm": per_vkm(r, "robust", 100), "assignment errors / 100 vkm": per_vkm(r, "robust_assignment", 100),
                         "lane changes / vkm": np.average(r["transitions_per_vkm"], weights=r["vehicle_km"]) if len(r) else np.nan,
                         "HGV > 1 m off centre": r["off_1.0_hgv"].sum() / max(r["n_samples_hgv"].sum(), 1),
                         "HGV within 0.5 m": r["hgv_within_0_5m"].sum() / max(r["hgv_centre_n"].sum(), 1)})  # fmt: skip
    t = pd.DataFrame(rows).set_index(["subset", "method"])
    lines = ["# HMM with the per-view offset and the Step 5 recommendation", "",
             to_markdown(t, "{:.3g}"), "",
             f"Rule: unexplained leader changes heuristic {lh:.4f} vs. HMM {lk:.4f} per vkm "
             f"({'within' if within(lh, lk) else 'not within'} 20 %); robust overtakings in campaign 1b {oh:.2f} vs. {ok:.2f} per 100 vkm "
             f"({'within' if within(oh, ok) else 'not within'} 20 %).", "",
             f"**Recommendation: {rec}** ({why}).", ""]  # fmt: skip
    (OUT_DIR / f"{PREFIX}step5.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / f"{PREFIX}step5.json").write_text(
        json.dumps({"recommendation": rec, "reason": why, "leader": [lh, lk], "overtakings_1b": [oh, ok]}),
        encoding="utf-8",
    )
    return lines, rec


def tables(m, step5_code: str) -> list:
    # Table 2a
    a_rows = []
    for setting in ("nocorr", "corr", "view"):
        row = {"correction": SETTINGS[setting]}
        for c in CAMPS:
            r = sel(m, setting, step5_code, c)
            row[c] = 100 * r["hgv_within_0_5m"].sum() / r["hgv_centre_n"].sum()
        r = sel(m, setting, step5_code)
        row["HGV > 1 m off assigned centre (all)"] = 100 * r["off_1.0_hgv"].sum() / r["n_samples_hgv"].sum()
        a_rows.append(row)
    row = {"correction": "(reference) cars"}
    for c in CAMPS:
        r = sel(m, "corr", step5_code, c)
        row[c] = 100 * r["car_within_0_5m"].sum() / r["car_centre_n"].sum()
    r = sel(m, "corr", step5_code)
    row["HGV > 1 m off assigned centre (all)"] = 100 * r["off_1.0_car"].sum() / r["n_samples_car"].sum()
    a_rows.append(row)
    ta = pd.DataFrame(a_rows).set_index("correction")

    def table_b(setting):
        rows = []
        for code, label in LEVELS:
            rows.append({"assignment": label,
                         "unexpl. leader ch./vkm all": per_vkm(sel(m, setting, code), "unexplained_leader_changes"),
                         "unexpl. leader ch./vkm campaign 1b": per_vkm(sel(m, setting, code, C1B), "unexplained_leader_changes"),
                         "lane changes/vkm all": np.average(sel(m, setting, code)["transitions_per_vkm"], weights=sel(m, setting, code)["vehicle_km"]),
                         "in-lane overtakings/100 vkm all": per_vkm(sel(m, setting, code), "robust", 100),
                         "in-lane overtakings/100 vkm campaign 1b": per_vkm(sel(m, setting, code, C1B), "robust", 100),
                         "in-lane overtakings/100 vkm congested": per_vkm(sel(m, setting, code, congested=True), "robust", 100)})  # fmt: skip
        t = pd.DataFrame(rows).set_index("assignment")
        vkm = {"all": sel(m, setting, "L4")["vehicle_km"].sum(), "campaign 1b": sel(m, setting, "L4", C1B)["vehicle_km"].sum(),
               "congested": sel(m, setting, "L4", congested=True)["vehicle_km"].sum()}  # fmt: skip
        return t, vkm

    tb, vkm_b = table_b("view")
    tb_c, vkm_c = table_b("corr")
    lines = ["# Tables 2a and 2b", "",
             "## Table 2a — perspective correction (share of HGV samples within ±0.5 m of a car lane centre, %, label-free; "
             f"last column: samples > 1 m off their assigned lane centre, Step 5 = {step5_code})", "", to_markdown(ta, "{:.1f}"), "",
             "## Table 2b — lane assignment, paper chain (offset per camera view)", "", to_markdown(tb, "{:.3g}"), "",
             "Vehicle-km: " + ", ".join(f"{k} {v:,.0f}" for k, v in vkm_b.items()), "",
             "## Table 2b with the constant offset per direction (report only)", "", to_markdown(tb_c, "{:.3g}"), "",
             "Vehicle-km: " + ", ".join(f"{k} {v:,.0f}" for k, v in vkm_c.items()), ""]  # fmt: skip
    (OUT_DIR / f"{PREFIX}tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def f1(x):
        return f"{x:.1f}"

    tex_a = ["% Supplementary table: perspective correction (generated by applications/ant2027/steps/perspective_tables.py)", r"{\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrr}", r"\hline",
             r" & \multicolumn{3}{c}{HGV samples within $\pm$0.5\,m of a car lane center (\%)} & HGV $>$1\,m off \\",
             r"Correction & " + " & ".join(CAMPS) + r" & lane center (\%) \\", r"\hline"]  # fmt: skip
    for label, r in ta.iterrows():
        tex_a.append(
            f"{label[0].upper() + label[1:]} & "
            + " & ".join(f1(r[c]) for c in CAMPS)
            + f" & {f1(r['HGV > 1 m off assigned centre (all)'])}"
            + r" \\"
        )
    tex_a += [r"\hline", r"\end{tabular}}", ""]
    (OUT_DIR / f"{PREFIX}table2a.tex").write_text("\n".join(tex_a), encoding="utf-8")

    def num(x, d=2):
        return f"{x:.{d}f}"

    tex_b = ["% Table 2b: lane assignment, paper chain with the HGV offset per camera view (generated by applications/ant2027/steps/perspective_tables.py)",
             r"{\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\hline",
             r" & \multicolumn{2}{c}{unexpl. leader changes/vkm} & lane changes/vkm & \multicolumn{3}{c}{in-lane overtakings/100\,vkm} \\",
             r"Assignment & all & campaign 1b & all & all & campaign 1b & congested \\", r"\hline"]  # fmt: skip
    for label, r in tb.iterrows():
        tex_b.append(
            f"{label} & {num(r.iloc[0], 3)} & {num(r.iloc[1], 3)} & {num(r.iloc[2])} & {num(r.iloc[3])} & {num(r.iloc[4])} & {num(r.iloc[5])}"
            + r" \\"
        )
    fmt = lambda v: f"{v:,.0f}".replace(",", r"\,")  # noqa: E731
    tex_b += [r"\hline", f"vehicle-km & {fmt(vkm_b['all'])} & {fmt(vkm_b['campaign 1b'])} & {fmt(vkm_b['all'])} & {fmt(vkm_b['all'])} & {fmt(vkm_b['campaign 1b'])} & {fmt(vkm_b['congested'])}" + r" \\",
              r"\hline", r"\end{tabular}}", ""]  # fmt: skip
    (OUT_DIR / f"{PREFIX}table2b.tex").write_text("\n".join(tex_b), encoding="utf-8")
    return lines


def main(metrics=None, out_dir=None, prefix=None):
    global OUT_DIR, PREFIX
    OUT_DIR, PREFIX = out_dir or RESULTS, prefix or "perspective_"
    m = pd.read_csv(metrics or RESULTS / "direction_metrics.csv")
    out = leader(m)
    s, rec = step5(m)
    out += s + tables(m, "L4" if rec == "heuristic" else "L5")
    print("\n".join(out).encode("ascii", "replace").decode())
    return rec


if __name__ == "__main__":
    main()
