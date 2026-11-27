# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Small checks of the paper chain.

1. Emergency corridor (StVO §11(2)) in site1b_r05 dir1 and site1b_r06 dir1: median lateral position of cars per lane (HMM
   labels, per-view offset, cache of ``assignment_runs.py``) in the speed classes < 10, 10–30, > 30 km/h, relative to the free-flow centre of
   the same lane and 50 m bin; shift of lane 3 vs lane 2 and share of affected samples (car moved > 0.5 m towards the
   corridor side: lane 3 to the left, lanes 1–2 to the right).
2. Figure 1a: median car d per lane over s with the view boundaries, before (projection only) and after the alignment,
   for site1b_r03 dir1; size of the joint car jump at the seams before / after the alignment.

Writes ``<out>/results/corridor_checks.md`` and ``figures/internal/corridor_checks/*.png``.
"""

# ruff: noqa: E501
import json

import numpy as np
import pandas as pd

from common import CACHE_ROOT, FIGURES, RESULTS, to_markdown

RUNS = CACHE_ROOT / "p10"
OUT = FIGURES / "internal" / "corridor_checks"
MM = 1 / 25.4


def corridor(plt, lines):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 60 * MM), sharey=True)
    for ax, tag in zip(axes, ("site1b_r05_pos", "site1b_r06_pos")):
        m = json.loads((RUNS / f"{tag}_meta.json").read_text(encoding="utf-8"))
        df = pd.read_parquet(
            RUNS / f"{tag}_view.parquet",
            columns=["id", "class", "pos_lon", "pos_lat", "speed", "lane_L5", "is_changing_lane"],
        )
        df = df[(df["pos_lon"] > 30) & (df["pos_lon"] < m["length_m"] - 30) & (df["class"] == "Car") & (df["lane_L5"] >= 1)
                & ~df["is_changing_lane"].fillna(False).astype(bool)].copy()  # fmt: skip
        df["vcls"] = pd.cut(df["speed"], [-1, 10, 30, 1e9], labels=["< 10", "10–30", "> 30"])
        df["bin"] = (df["pos_lon"] // 50).astype(int)
        ref = df[df["vcls"] == "> 30"].groupby(["bin", "lane_L5"])["pos_lat"].median()
        df["dev"] = (
            df["pos_lat"].to_numpy() - ref.reindex(pd.MultiIndex.from_arrays([df["bin"], df["lane_L5"]])).to_numpy()
        )
        top = int(df["lane_L5"].max())
        side = np.where(df["lane_L5"] == top, 1.0, -1.0)  # corridor: left lane to the left (+d), others to the right
        df["towards"] = df["dev"] * side
        for (v, la), g in df.groupby(["vcls", "lane_L5"], observed=True):
            rows.append({"direction": tag, "speed [km/h]": v, "lane": int(la), "samples": len(g),
                         "median d [m]": g["pos_lat"].median(), "median shift vs > 30 km/h [m]": g["dev"].median(),
                         "share moved > 0.5 m towards corridor": float((g["towards"] > 0.5).mean())})  # fmt: skip
        for la, g in df.groupby("lane_L5"):
            med = g.groupby("vcls", observed=True)["pos_lat"].median()
            ax.plot(range(len(med)), med.to_numpy(), "o-", ms=3, lw=0.8, label=f"lane {la}")
        ax.set_xticks(range(3), ["< 10", "10–30", "> 30"])
        ax.set(title=tag.replace("_pos", " dir1"), xlabel="speed [km/h]")
    axes[0].set_ylabel("median car d [m]")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "corridor_site1b_r05_r06_dir1.png", dpi=200)
    plt.close(fig)
    t = pd.DataFrame(rows).set_index(["direction", "speed [km/h]", "lane"])
    gap = []
    for d, g in t.groupby(level=0):
        g = g.droplevel(0)
        top = g.index.get_level_values("lane").max()
        sp = {
            v: g.loc[(v, top), "median d [m]"] - g.loc[(v, top - 1), "median d [m]"]
            for v in ("< 10", "10–30", "> 30")
            if (v, top) in g.index and (v, top - 1) in g.index
        }
        gap.append({"direction": d, **{f"d(lane {top}) − d(lane {top - 1}) at {k} km/h [m]": x for k, x in sp.items()}})
    lines += ["## 1 Emergency corridor (site1b_r05 dir1, site1b_r06 dir1; cars, HMM labels, per-view offset)", "", to_markdown(t, "{:.3g}"), "",
              "Distance between the two leftmost lane centres by speed:", "", to_markdown(pd.DataFrame(gap).set_index("direction"), "{:.3g}"), "",
              "Figure: `figures/internal/corridor_checks/corridor_site1b_r05_r06_dir1.png`.", ""]  # fmt: skip


def fig1a_alignment(plt, lines):
    import trajlab
    from chain_quality import default_config  # noqa: F401  (paper chain settings are not needed here)
    from recordings import load_recording

    key, tag = "site1b_r03", "site1b_r03_pos"
    vm = json.loads((RUNS / f"{tag}_view_meta.json").read_text(encoding="utf-8"))
    bounds = vm["view_boundaries_m"]
    raw = load_recording(key)
    ref = trajlab.estimate_ref_lines(raw)[0]
    sub = raw[raw["orientation"] == 1]
    proj = pd.DataFrame(trajlab.processing.project_onto_centerline(sub, ref))
    after = pd.read_parquet(
        RUNS / f"{tag}_view.parquet", columns=["id", "datum", "class", "pos_lon", "pos_lat", "lane_L5"]
    )
    lab = after[["id", "datum", "lane_L5"]]
    proj = proj.merge(lab, on=["id", "datum"], how="inner")
    fig = None
    import matplotlib.pyplot as _plt  # noqa: F401

    fig, ax = plt.subplots(figsize=(160 * MM, 60 * MM))
    jumps = []
    for name, d, ls in (("before alignment (projection)", proj, ":"), ("after alignment", after, "-")):
        c = d[(d["class"] == "Car") & (d["lane_L5"] >= 1)]
        b = c["pos_lon"] // 25 * 25 + 12.5
        med = c.groupby([b, c["lane_L5"]])["pos_lat"].median().unstack()
        med = med[(med.index > 30) & (med.index < med.index.max() - 30)]
        for la in med.columns:
            ax.plot(med.index, med[la], ls=ls, lw=0.8, color=f"C{int(la) - 1}", label=f"lane {la}, {name}")
        for x in bounds:
            lo = med[(med.index > x - 100) & (med.index < x - 25)].median()
            hi = med[(med.index > x + 25) & (med.index < x + 100)].median()
            jumps.append(
                {"stage": name, "seam [m]": x, **{f"lane {la} jump [m]": hi[la] - lo[la] for la in med.columns}}
            )
    for x in bounds:
        ax.axvline(x, color="0.4", lw=0.5, ls="--")
    ax.set(
        xlabel="s [m]",
        ylabel="median car d [m]",
        title="site1b_r03 dir1: car lane centres before / after the alignment",
    )
    ax.legend(frameon=False, fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig1a_alignment_site1b_r03_dir1.png", dpi=200)
    plt.close(fig)
    jt = pd.DataFrame(jumps).set_index(["stage", "seam [m]"])
    lines += ["## 2 Figure 1a: car lane centres at the view boundaries (site1b_r03 dir1)", "",
              "Jump = median car d in 25–100 m after the seam minus 25–100 m before it (per lane, HMM labels of the paper chain).", "",
              to_markdown(jt, "{:.2f}"), "", "Figure: `figures/internal/corridor_checks/fig1a_alignment_site1b_r03_dir1.png`.", ""]  # fmt: skip


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7})
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Corridor and alignment checks (numbers)", ""]
    corridor(plt, lines)
    fig1a_alignment(plt, lines)
    (RESULTS / "corridor_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
