# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Lane assignment and lane changes on NGSIM: read -> run the pipeline -> lane-change table -> compare with Lane_ID.

The steps of docs/examples/ngsim_lane_changes.md. The data are not downloaded: get the vehicle-trajectory files of
I-80 or US-101 from data.transportation.gov and give their root folder (the one with ``i-80/`` and ``us-101/``) with
``--ngsim-dir`` or ``TRAJLAB_NGSIM_DIR``.

Usage::

    python examples/ngsim_lane_changes.py --ngsim-dir path/to/NGSIM [--site us-101] [--preset ngsim] [--minutes 5]
        [--out folder]

Writes ``lane_changes.csv`` (one row per lane change), ``comparison.csv`` (trajlab labels and the provider's
``Lane_ID``) and, with matplotlib installed, ``lane_labels.png`` and ``durations.png`` into ``--out``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import trajlab
from trajlab import conventions as C
from trajlab import env
from trajlab.config import site_pipeline_config
from trajlab.analysis.quality.lane_metrics import consistency_metrics, method_agreement

#: One 15-minute period per site, as distributed by data.transportation.gov (``.txt`` originals; the ``.csv``
#: exports of some periods were truncated by a spreadsheet program, docs/readers.md).
PERIODS = {
    "i-80": Path("i-80") / "data" / "0400pm-0415pm" / "trajectories-0400-0415.txt",
    "us-101": Path("us-101") / "data" / "0750am-0805am" / "trajectories-0750am-0805am.txt",
}
#: Site file of each site for the preset ``ngsim`` (lanes and the zones of all ramps; docs/adapting_configuration.md).
SITE_FILES = {"i-80": "ngsim_i80", "us-101": "ngsim_us101"}
#: A label change undone within this time counts as flicker [s] (default of ``consistency_metrics``).
FLICKER_WINDOW_S = 2.0
#: Columns of the lane-change table and their names in the output (units in docs/examples/ngsim_lane_changes.md).
LANE_CHANGE_COLUMNS = {
    C.ID: "vehicle",
    "time_start": "start",
    "time_cross": "crossing",
    "time_end": "end",
    "lane_before": "from_lane",
    "lane_after": "to_lane",
    "duration_sec": "duration_s",
    "lc_direction": "direction",
    "detected_by": "detected_by",
}
#: Margin [s] before the start and after the end of the lane change in the figure of one vehicle.
MARGIN_S = 8.0


def main() -> int:
    """Run the example.

    Returns:
        0.

    Raises:
        FileNotFoundError: If the NGSIM file of the site is not found.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ngsim-dir", default=env.get("TRAJLAB_NGSIM_DIR"), help="NGSIM root (TRAJLAB_NGSIM_DIR)")
    parser.add_argument("--site", choices=sorted(PERIODS), default="i-80")
    parser.add_argument(
        "--preset",
        choices=("roadside_camera", "ngsim"),
        default="roadside_camera",
        help="roadside_camera with the lanes of the reader, or ngsim with the site file of the site",
    )
    parser.add_argument("--minutes", type=float, default=5.0, help="vehicles that enter in the first N minutes")
    parser.add_argument("--out", default="ngsim_lane_changes", help="output folder")
    args = parser.parse_args()
    path = Path(args.ngsim_dir or ".") / PERIODS[args.site]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: give the NGSIM root with --ngsim-dir or TRAJLAB_NGSIM_DIR")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. read one period (feet -> meters, road-aligned) and keep the vehicles that enter in the first minutes
    raw = trajlab.read_dataset("ngsim", path, site=args.site)
    raw = first_minutes(raw, args.minutes)
    # 2. roadside_camera: lanes and auxiliary lane from the reader, chain for roadside cameras (no perspective
    #    correction, no stitching); ngsim: adapted to NGSIM (no alignment, no conflict resolution, detector threshold
    #    above the lateral-speed noise), lanes and all ramps from the site file
    if args.preset == "ngsim":
        site = site_pipeline_config(SITE_FILES[args.site])
    else:
        site = trajlab.site_config_from_attrs(raw)
    config = trajlab.load_preset(args.preset, site=site)
    result = trajlab.run_pipeline_detailed(raw, None, config)
    tracks, events = result.tracks, result.events
    # 3. one row per lane change
    table = lane_change_table(events)
    table.to_csv(out_dir / "lane_changes.csv", index=False)
    # 4. agreement with the provider's Lane_ID (neither is ground truth)
    comparison = compare_with_provider(tracks)
    comparison.to_csv(out_dir / "comparison.csv")
    print(f"{tracks[C.ID].nunique()} vehicles, {len(table)} lane changes -> {out_dir / 'lane_changes.csv'}")
    print(comparison.round(3).to_string())
    try:
        import matplotlib  # noqa: F401  (extra "plots")
    except ImportError:
        print("matplotlib not installed (pip install trajlab[plots]): no figures")
    else:
        plot_figures(tracks, table, out_dir)
    return 0


def first_minutes(raw: pd.DataFrame, minutes: float) -> pd.DataFrame:
    """Return the samples of the vehicles whose first sample lies in the first ``minutes`` of the period."""
    first = raw.groupby(C.ID)[C.TIME].min()
    keep = first[first < raw[C.TIME].min() + pd.Timedelta(minutes=minutes)].index
    out = raw[raw[C.ID].isin(keep)].copy()
    out.attrs = raw.attrs
    return out


def lane_change_table(events: pd.DataFrame) -> pd.DataFrame:
    """Return one row per lane change, with the corrected lanes before and after it.

    Columns: vehicle, start, line crossing, end, lanes before and after, duration [s] and direction (+1 left, -1
    right).
    """
    changes = events[events["event_type"] == "lane_change"]
    return changes[list(LANE_CHANGE_COLUMNS)].rename(columns=LANE_CHANGE_COLUMNS).reset_index(drop=True)


def compare_with_provider(tracks: pd.DataFrame) -> pd.DataFrame:
    """Compare the trajlab lanes with the provider's ``Lane_ID`` (``lane_gt``, renumbered from the right).

    Returns:
        One row per labelling (trajlab, Lane_ID) with the label changes and flickers (per vehicle-km), and the
        share of samples on which both agree.
    """
    rows = {}
    for name, col in (("trajlab", C.LANE_FIXED), ("Lane_ID", C.LANE_GT)):
        m = consistency_metrics(tracks, col, FLICKER_WINDOW_S)
        rows[name] = {key: m[key] for key in ("transitions", "transitions_per_vehicle_km", "flicker",
                                               "flicker_per_vehicle_km", "vehicle_km")}  # fmt: skip
    table = pd.DataFrame(rows).T
    table["agreement"] = method_agreement(tracks, tracks, C.LANE_FIXED, C.LANE_GT)["agreement"]
    return table


def plot_figures(tracks: pd.DataFrame, table: pd.DataFrame, out_dir: Path) -> None:
    """Draw the lateral position and both labels of one vehicle with a lane change, and the lane-change durations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from trajlab.visualization import style

    size = style.figure_size_in(0.5)  # half the print width; 800 px wide PNG
    dpi = 800 / size[0]
    plt.rcParams.update(style.matplotlib_rc())
    one = _example_change(tracks, table)
    g = tracks[tracks[C.ID] == one["vehicle"]].sort_values(C.TIME)
    t = (g[C.TIME] - one["start"]).dt.total_seconds()
    window = t.between(-MARGIN_S, (one["end"] - one["start"]).total_seconds() + MARGIN_S)
    g, t = g[window.to_numpy()], t[window]
    fig, (ax_d, ax_l) = plt.subplots(2, 1, figsize=size, sharex=True, layout="constrained", height_ratios=(1.4, 1.0))
    duration = (one["end"] - one["start"]).total_seconds()
    ax_d.axvspan(0.0, duration, color=style.ACCENT, alpha=0.15, lw=0, label="lane change (trajlab)")
    ax_d.plot(t, g[C.POS_LAT], color=style.CAR, ls=style.LINESTYLE["car"], lw=1.2)
    ax_d.set(ylabel="d lateral [m]")
    ax_d.legend(loc="upper right")
    ax_l.step(t, g[C.LANE_GT], where="post", color=style.REFERENCE, lw=2.2, label="Lane_ID (provider)")
    ax_l.step(t, g[C.LANE_FIXED], where="post", color=style.ESTIMATE, lw=1.2, label="trajlab")
    ax_l.set(xlabel="time from the start of the lane change [s]", ylabel="lane")
    ax_l.legend(loc="upper right")
    fig.savefig(out_dir / "lane_labels.png", dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    bins = range(0, int(table["duration_s"].max()) + 2)
    kinds = sorted(table["detected_by"].unique())
    groups = [table.loc[table["detected_by"] == kind, "duration_s"] for kind in kinds]
    colors = {"detector+hmm": style.ESTIMATE, "hmm": style.SECONDARY}
    hatches = {"detector+hmm": "", "hmm": "////"}
    ax.hist(groups, bins=bins, stacked=True, color=[colors[k] for k in kinds], hatch=[hatches[k] for k in kinds],
            edgecolor="white", lw=0.3, label=kinds)  # fmt: skip
    ax.legend(title="detected by", loc="upper right")
    # the duration of a maneuver is defined by the detector interval; "hmm" changes have none (docs/output_format.md)
    median = table.loc[table["detected_by"] == "detector+hmm", "duration_s"].median()
    ax.axvline(median, color=style.TEXT, ls=":", lw=0.8)
    ax.annotate(f"median {median:.1f} s (detector+hmm)", (median, ax.get_ylim()[1]), xytext=(4, -10),
                textcoords="offset points")  # fmt: skip
    ax.set(xlabel="duration of the lane change [s]", ylabel="lane changes")
    fig.savefig(out_dir / "durations.png", dpi=dpi, metadata={"Software": None})
    plt.close(fig)


def _example_change(tracks: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """Return the first lane change of a vehicle with one change, observed ``MARGIN_S`` before and after it."""
    span = tracks.groupby(C.ID)[C.TIME].agg(["min", "max"])
    single = table[table["vehicle"].map(table["vehicle"].value_counts()) == 1].join(span, on="vehicle")
    margin = pd.Timedelta(seconds=MARGIN_S)
    observed = (single["start"] - single["min"] >= margin) & (single["max"] - single["end"] >= margin)
    return single[observed & (single["detected_by"] == "detector+hmm")].iloc[0]


if __name__ == "__main__":
    raise SystemExit(main())
