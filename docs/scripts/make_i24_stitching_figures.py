# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Draw the figures of ``docs/experimental/i24_stitching.md`` into ``docs/assets/experimental/i24/``.

The figures are drawn from the outputs of the stitching experiment, nothing is computed again: the pipeline runs of the
2022-11-22 development windows (unstitched and N2v3_K), the survival per camera break, the upper bound (oracle) and
the rejection reasons of the obvious pairs. The outputs are not shipped (they hold trajectories of I-24 MOTION); give
their folder. About 1 min.

Usage (from the repository root)::

    python docs/scripts/make_i24_stitching_figures.py OUTPUTS [--out docs/assets/experimental/i24]

``OUTPUTS`` holds ``runs/<window>_{none,N2v3_K}/tracks.parquet``,
``sections/breaks_<window>.csv``, ``oracle/oracle_table.csv`` and ``obvious/<variant>_reasons.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trajlab import conventions as C  # noqa: E402
from trajlab.io.readers.i24_motion_day import compute_i24motion_mm  # noqa: E402
from trajlab.visualization import style  # noqa: E402

#: Development windows of 2022-11-22: name -> (label, direction).
WINDOWS = {
    "dev_wb_0730": ("WB 07:30, congested", -1),
    "dev_wb_0910": ("WB 09:10, free flow", -1),
    "dev_eb_0730": ("EB 07:30, free flow", 1),
}
#: Excerpt of the time-space diagram: window, lane, start after the window start [s], duration [s], road length [m].
EXCERPT = ("dev_wb_0910", 2, 240.0, 150.0, 1000.0)
#: Variants of the rejection figure, in the order of the page.
REASON_VARIANTS = ("B", "N2", "N2v3_K")
#: Rejection reasons, grouped for the figure: label -> columns of ``<variant>_reasons.csv``.
REASONS = {
    "class or length": ("dimensions",),
    "lateral": ("lateral", "overlap_dy"),
    "envelope": ("envelope", "overlap_dx"),
    "too short": ("min_length",),
    "cascade order": ("tail_continued", "head_preceded"),
    "assignment": ("not_rejected", "ambiguous", "outside_log_box"),
}
#: Width of the PNG files [px]; the files stay below about 300 kB.
WIDTH_PX = 1400


def main() -> None:
    """Draw the four figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outputs", help="folder of the outputs of the stitching experiment")
    parser.add_argument("--out", default="docs/assets/experimental/i24")
    args = parser.parse_args()
    src, out = Path(args.outputs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(style.matplotlib_rc())
    plot_timespace(src, out / "timespace.png")
    plot_survival(src, out / "survival.png")
    plot_oracle(src, out / "oracle.png")
    plot_reasons(src, out / "obvious_reasons.png")


def _save(fig: plt.Figure, path: Path, width_px: int = WIDTH_PX) -> None:
    """Save at ``width_px`` without metadata."""
    fig.savefig(path, dpi=width_px / fig.get_figwidth(), metadata={"Software": None})
    plt.close(fig)


def plot_timespace(src: Path, path: Path) -> None:
    """Time-space diagram of one lane: unstitched and N2v3_K, joints marked."""
    window, lane, start_s, duration_s, road_m = EXCERPT
    columns = [C.ID, C.TIME, C.POS_LON, C.LANE_FIXED, "fragment_id", "off_mainline"]
    fig, axes = plt.subplots(1, 2, figsize=style.figure_size_in(1.0, 0.45), sharey=True, layout="constrained")
    for ax, variant, label in ((axes[0], "none", "(a) unstitched"), (axes[1], "N2v3_K", "(b) N2v3_K")):
        tracks = pd.read_parquet(src / "runs" / f"{window}_{variant}" / "tracks.parquet", columns=columns)
        tracks = tracks[~tracks["off_mainline"]]
        t0 = tracks[C.TIME].min() + pd.Timedelta(seconds=start_s)
        lo = float(tracks[C.POS_LON].median()) - road_m / 2
        in_time = (tracks[C.TIME] >= t0) & (tracks[C.TIME] < t0 + pd.Timedelta(seconds=duration_s))
        cut = tracks[in_time & tracks[C.POS_LON].between(lo, lo + road_m) & (tracks[C.LANE_FIXED] == lane)]
        for _, track in cut.groupby(C.ID):
            seconds = (track[C.TIME] - t0).dt.total_seconds()
            ax.plot(seconds, track[C.POS_LON] - lo, color=style.CAR, lw=0.5)
            joint = track["fragment_id"].ne(track["fragment_id"].shift()) & (track.index != track.index[0])
            if joint.any():
                ax.plot(seconds[joint], (track[C.POS_LON] - lo)[joint], "x", color=style.ERROR, ms=2.5, mew=0.6)
        ax.set_xlabel("time [s]")
        ax.text(0.02, 0.97, label, transform=ax.transAxes, fontweight="bold", va="top")
    axes[0].set_ylabel("position along the road [m]")
    _save(fig, path, width_px=1100)  # many thin lines: a smaller raster keeps the file below 300 kB


def plot_survival(src: Path, path: Path) -> None:
    """Survival per camera break along the road, unstitched and N2v3_K, one panel per window."""
    fig, axes = plt.subplots(3, 1, figsize=style.figure_size_in(1.0, 0.8), layout="constrained")
    for ax, (window, (label, direction)) in zip(axes, WINDOWS.items()):
        breaks = pd.read_csv(src / "sections" / f"breaks_{window}.csv")
        for variant, marker, colour, name in (("none", "o", style.SECONDARY, "unstitched"),
                                              ("N2v3_K", "^", style.CAR, "N2v3_K")):  # fmt: skip
            part = breaks[breaks["variant"] == variant]
            ax.plot(compute_i24motion_mm(part["break_s"].to_numpy(), direction), part["survive"], marker,
                    color=colour, ms=2.5, label=name)  # fmt: skip
        ax.axhline(0.98, color=style.ACCENT, lw=0.6, ls="--")
        ax.set(ylim=(0.0, 1.05), ylabel="survival")
        ax.text(0.0, 1.03, label, transform=ax.transAxes, fontweight="bold")
        if direction < 0:
            ax.invert_xaxis()
    axes[0].legend(loc="lower right", ncols=2)
    axes[-1].set_xlabel("mile marker of the camera break [mi]")
    _save(fig, path)


def plot_oracle(src: Path, path: Path) -> None:
    """Upper bound (tails with a candidate within 5, 10, 15 s) against the share linked by B and N2."""
    table = pd.read_csv(src / "oracle" / "oracle_table.csv")
    cells = table[table["tails"] >= 1000].reset_index(drop=True)
    labels = [f"{WINDOWS[w][0].split(',')[0]}\n{s}" for w, s in zip(cells["window"], cells["state"])]
    x = np.arange(len(cells))
    fig, ax = plt.subplots(figsize=style.figure_size_in(1.0, 0.4), layout="constrained")
    for column, colour, name in (("bound_15s", style.BAND, "candidate within 15 s"),
                                 ("bound_10s", style.GRID, "within 10 s"),
                                 ("bound_5s", style.LANE_CENTRE, "within 5 s")):  # fmt: skip
        ax.bar(x, cells[column], width=0.7, color=colour, edgecolor=style.SECONDARY, lw=0.3, label=name)
    ax.plot(x - 0.15, cells["linked_B"], "o", color=style.SECONDARY, ms=3, label="linked by B")
    ax.plot(x + 0.15, cells["linked_N2"], "^", color=style.CAR, ms=3, label="linked by N2")
    ax.set(xticks=x, xticklabels=labels, ylabel="share of the tails at a break", ylim=(0.0, 1.0))
    ax.legend(loc="upper left", ncols=3)
    _save(fig, path)


def plot_reasons(src: Path, path: Path) -> None:
    """First rejecting test of the obvious pairs left unlinked, per variant, all windows."""
    shares = {}
    for variant in REASON_VARIANTS:
        counts = pd.read_csv(src / "obvious" / f"{variant}_reasons.csv").drop(columns=["window", "state"]).sum()
        grouped = pd.Series({label: counts.reindex(list(cols)).fillna(0).sum() for label, cols in REASONS.items()})
        shares[variant] = grouped
    table = pd.DataFrame(shares).T
    fig, ax = plt.subplots(figsize=style.figure_size_in(1.0, 0.35), layout="constrained")
    left = np.zeros(len(table))
    colours = (style.CAR, style.HGV, style.MEDIUM_VEHICLE, style.ERROR, style.SECONDARY, style.LANE_CENTRE)
    hatches = ("", "///", "...", "\\\\\\", "xx", "")
    for (label, values), colour, hatch in zip(table.items(), colours, hatches):
        ax.barh(table.index, values, left=left, color=colour, hatch=hatch, edgecolor="white", lw=0.3, label=label)
        left += values.to_numpy()
    ax.set(xlabel="obvious pairs left unlinked (2022-11-22, three development windows)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", ncols=3)
    _save(fig, path)


if __name__ == "__main__":
    main()
