# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION: a time window of a day file -> corrected, assigned (and optionally stitched) tracks -> quality gate.

The steps of docs/datasets/i24_motion.md. The data are not downloaded: get the day archives of INCEPTION v1.0 from
i24motion.org/data (e.g. ``11-22-2022.zip``) and give their folder with ``--i24-dir`` or ``TRAJLAB_I24_DIR``. Cite
Gloudemans et al. (2023) when you publish results.

Usage::

    python examples/i24/run_window.py --i24-dir path/to/I24MOTION --day 11-22-2022 --start 09:10 --minutes 10 \
        --direction wb [--stitching experimental] [--out folder]

Writes into ``--out``: the window as time buckets (``window/``, read once), ``tracks.parquet`` and ``events.parquet``
(positions off the main carriageway without a lane, ``off_mainline``), ``lateral_table.csv`` (the lateral table
used), ``preparation_counts.csv``, with stitching ``links.csv``, and ``gate.csv`` (per lane change and analysis:
passes, reason) with ``gate_summary.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trajlab import conventions as C
from trajlab import env
from trajlab.analysis.quality.gate import detect_gate_events, evaluate_gate, spawn_vanish_rates, track_ends
from trajlab.datasets import i24

#: Analyses gated on the main carriageway (merges from the auxiliary lane need the ramp side, which is off it).
ANALYSES = ("lane_change", "follower_reaction")


def main() -> int:
    """Run the example.

    Returns:
        0.

    Raises:
        FileNotFoundError: If the day archive is not found.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--i24-dir", default=env.get("TRAJLAB_I24_DIR"), help="folder of the day archives")
    parser.add_argument("--day", default="11-22-2022", help="day archive without .zip (MM-DD-YYYY)")
    parser.add_argument("--start", default="09:10", help="start of the window, local time HH:MM")
    parser.add_argument("--minutes", type=float, default=10.0, help="length of the window")
    parser.add_argument("--direction", choices=("eb", "wb"), default="wb")
    parser.add_argument("--stitching", choices=("none", "experimental"), default="none")
    parser.add_argument("--out", default="i24_window", help="output folder")
    args = parser.parse_args()
    day_file = Path(args.i24_dir or ".") / f"{args.day}.zip"
    if not day_file.exists():
        raise FileNotFoundError(f"{day_file} not found: give the folder with --i24-dir or TRAJLAB_I24_DIR")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    direction = 1 if args.direction == "eb" else -1
    month, day, year = args.day.split("-")
    start = pd.Timestamp(f"{year}-{month}-{day} {args.start}")

    # 1. the window from the day file (once; a second call reuses the buckets), in metres with the corridor's origin
    folder = i24.read_i24motion_day(day_file, start, start + pd.Timedelta(minutes=args.minutes),
                                    out_dir=out / "window", direction=direction)  # fmt: skip
    window = i24.read_i24motion_window(folder, direction)
    # 2. table of the traffic state, preparation, (experimental) stitching, lanes on the main carriageway
    options = i24.I24MotionOptions(stitching=args.stitching)
    result = i24.run_i24motion(window, "i24_motion", options=options)
    result.tracks.to_parquet(out / "tracks.parquet")
    result.events.to_parquet(out / "events.parquet")
    result.table.to_csv(out / "lateral_table.csv", index=False)
    pd.Series(result.counts).to_csv(out / "preparation_counts.csv", header=["count"])
    if len(result.links):
        result.links.to_csv(out / "links.csv", index=False)
    # 3. the data-quality gate on the result: which lane changes an event-level analysis could use
    mainline = result.tracks[~result.tracks["off_mainline"]]
    lanes = mainline.loc[mainline[C.LANE_FIXED] >= 1, C.POS_LON]
    view = (float(lanes.quantile(0.001)), float(lanes.quantile(0.999)))
    ends = track_ends(mainline, view)
    events = detect_gate_events(result.events)
    flags = pd.concat(
        [evaluate_gate(mainline, events, analysis, view=view, ends=ends).assign(analysis=analysis)
         for analysis in ANALYSES],
        ignore_index=True,
    )  # fmt: skip
    flags.to_csv(out / "gate.csv", index=False)
    usable = flags[~flags["reason"].isin(["censored", "not_applicable"])] if len(flags) else flags
    summary = (
        usable.groupby("analysis")["passes"].agg(usable="size", pass_share="mean") if len(usable) else pd.DataFrame()
    )
    summary.to_csv(out / "gate_summary.csv")
    rates = spawn_vanish_rates(mainline, view, ends=ends)
    print(f"{result.tracks[C.ID].nunique()} tracks, {len(events)} lane changes; stitching {args.stitching}")
    print(f"track starts / ends inside the view per vehicle-km: {rates['spawn_per_vkm']:.2f} / "
          f"{rates['vanish_per_vkm']:.2f}")  # fmt: skip
    print(summary.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
