# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Quickstart: read data -> run the pipeline -> the lane-change events -> one figure (synthetic data, no download)."""

import trajlab
from trajlab.visualization.plots.sites import lateral_density

raw = trajlab.examples.synthetic_motorway(duration_s=40.0)  # synthetic drone data with HGVs and a camera hand-over
# a real recording instead: raw = trajlab.read_dataset("highd", 1, "path/to/highD.zip", direction=2)
ref_east, ref_west = trajlab.estimate_ref_lines(raw)  # one reference line per travel direction
config = trajlab.load_preset("drone_hgv_paper", site={"lanes": {"n_main_lanes": 3}})
result = trajlab.run_pipeline_detailed(raw[raw["orientation"] > 0], ref_east, config)
out, events = result.tracks, result.events

lane_changes = events[events["event_type"] == "lane_change"]
print(f"{out['id'].nunique()} vehicles, {len(lane_changes)} lane changes")
print(lane_changes[["id", "time_cross", "lane_before", "lane_after"]].head())

fig, ax = lateral_density(out)  # where the vehicles drive: lateral position along the road
fig.savefig("quickstart.png", dpi=150, bbox_inches="tight")
