# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Draw the figures of ``docs/datasets/i24_motion.md`` into ``docs/assets/i24/`` from one I-24 MOTION window.

The window is a folder of ``read_i24motion_day`` (one direction). The figures need no pipeline run: they show the
lateral correction and the experimental stitching on the prepared positions. The data are not shipped: give a window
of your own (INCEPTION v1.0, i24motion.org/data). The figures of the page were drawn from westbound 2022-11-22
09:10-09:20 (free flow); about 1 min.

Usage (from the repository root)::

    python docs/scripts/make_i24_figures.py WINDOW_FOLDER --direction -1 [--out docs/assets/i24]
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
from trajlab.datasets import i24  # noqa: E402
from trajlab.experimental import i24_stitching as S  # noqa: E402
from trajlab.visualization import style  # noqa: E402

#: Excerpt of the time-space diagram: lane, length of the road [m] and time [s] from the window start.
EXCERPT_LANE, EXCERPT_ROAD_M, EXCERPT_S = 2, 800.0, 120.0
#: Width of the PNG files [px].
WIDTH_PX = 1400


def main() -> None:
    """Draw the two figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("window", help="folder of read_i24motion_day")
    parser.add_argument("--direction", type=int, default=-1)
    parser.add_argument("--out", default="docs/assets/i24")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(style.matplotlib_rc())
    window = i24.read_i24motion_window(args.window, args.direction)
    state, _ = i24.estimate_i24motion_window_state(window)
    table = i24.read_i24motion_reference_table(args.direction, state)
    prepared = i24.run_i24motion_preparation(window, table).positions
    breaks = np.asarray(table.attrs["handovers_lon"], dtype=float)
    plot_sawtooth(window, prepared, breaks, args.direction, out / "sawtooth.png")
    stitched = S.stitch_i24motion(prepared).positions
    plot_timespace(prepared, stitched, out / "timespace.png")


def _deviation(positions: pd.DataFrame) -> pd.DataFrame:
    """Lane centres per 20-m section minus their running median over 500 m [m], all four lanes."""
    centres = i24.estimate_i24motion_lane_centres(positions).set_index("lon")[["c1", "c2", "c3", "c4"]]
    smooth = centres.rolling(25, center=True, min_periods=5).median()
    return centres - smooth


def plot_sawtooth(window: pd.DataFrame, prepared: pd.DataFrame, breaks: np.ndarray, direction: int, path: Path) -> None:
    """Lane-centre deviation along the road before and after the lateral correction, camera breaks marked."""
    raw = window[~i24.detect_i24motion_other_carriageway(window).to_numpy() & window["in_window"].to_numpy()]
    fig, axes = plt.subplots(2, 1, figsize=style.figure_size_in(1.0, 0.55), sharex=True, layout="constrained")
    for ax, frame, label in ((axes[0], raw, "(a) provider positions"), (axes[1], prepared, "(b) corrected")):
        dev = _deviation(frame[frame["in_window"]])
        mm = i24.compute_i24motion_mm(dev.index.to_numpy(), direction)
        for b in breaks:
            ax.axvline(float(i24.compute_i24motion_mm(b, direction)), color=style.ACCENT, lw=0.4, ls="--", alpha=0.6)
        ax.plot(mm, dev.mean(axis=1), color=style.TEXT, lw=0.8)
        ax.set(ylabel="lane centre - median [m]", ylim=(-1.0, 1.0))
        ax.text(0.01, 0.9, label, transform=ax.transAxes, fontweight="bold")
    axes[1].set_xlabel("mile marker [mi]")
    if direction < 0:
        axes[1].invert_xaxis()  # direction of travel from left to right
    fig.savefig(path, dpi=WIDTH_PX / fig.get_figwidth(), metadata={"Software": None})
    plt.close(fig)


def plot_timespace(prepared: pd.DataFrame, stitched: pd.DataFrame, path: Path) -> None:
    """Time-space diagram of one lane: the provider's fragments and the vehicles of the stitching."""
    t0 = prepared[C.TIME].min() + pd.Timedelta(seconds=60)
    lo = float(prepared[C.POS_LON].median()) - EXCERPT_ROAD_M / 2
    fig, axes = plt.subplots(1, 2, figsize=style.figure_size_in(1.0, 0.45), sharey=True, layout="constrained")
    for ax, frame, label in ((axes[0], prepared, "(a) provider fragments"), (axes[1], stitched, "(b) stitched")):
        in_time = (frame[C.TIME] >= t0) & (frame[C.TIME] < t0 + pd.Timedelta(seconds=EXCERPT_S))
        in_lane = frame[C.POS_LON].between(lo, lo + EXCERPT_ROAD_M) & (frame["lane_pt"] == EXCERPT_LANE)
        cut = frame[in_time & in_lane]
        for _, track in cut.groupby(C.ID):
            seconds = (track[C.TIME] - t0).dt.total_seconds()
            ax.plot(seconds, track[C.POS_LON] - lo, color=style.CAR, lw=0.5)
            if "fragment_id" in track and track["fragment_id"].nunique() > 1:
                joint = track["fragment_id"].ne(track["fragment_id"].shift()) & (track.index != track.index[0])
                ax.plot(seconds[joint], (track[C.POS_LON] - lo)[joint], "x", color=style.ERROR, ms=2.5, mew=0.6)
        ax.set_xlabel("time [s]")
        ax.text(0.02, 0.95, label, transform=ax.transAxes, fontweight="bold", va="top")
    axes[0].set_ylabel("position along the road [m]")
    fig.savefig(path, dpi=WIDTH_PX / fig.get_figwidth(), metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
