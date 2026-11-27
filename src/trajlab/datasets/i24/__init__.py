# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION (Gloudemans et al. 2023): from the provider's day files to lanes on the main carriageway.

I-24 MOTION records a 4-mile freeway near Nashville with about 300 pole cameras; the provider delivers trajectory
fragments in road coordinates, one per camera view. Before the pipeline, these fragments need a preparation that
no other dataset needs: the lateral error of each camera's mapping to the road, fragments of the other carriageway,
the ramps, and the settling at the fragment ends. This package does that; ``docs/datasets/i24_motion.md`` explains
why, what it supports and what it does not.

The workflow, each step one call::

    from trajlab.datasets import i24

    window = i24.read_i24motion_day("11-22-2022.zip", "2022-11-22 09:10", "2022-11-22 09:20", out_dir="wb_0910",
                                    direction=-1)
    raw = i24.read_i24motion_window(window, direction=-1)
    result = i24.run_i24motion(raw, "i24_motion")  # table by traffic state, preparation, lanes, settling labels

Modules: ``trajlab.io.readers.i24_motion_day`` (the day-file reader and the corridor's mile markers, re-exported
here), ``lateral`` (correction M4 and the shipped tables), ``preparation`` (filters and masks), ``ramps`` (the
ramp-aligned frame), ``interchanges`` (excerpts around one interchange) and ``runner`` (``run_i24motion``). The
stitching of the fragments is experimental: ``trajlab.experimental.i24_stitching``.
"""

from trajlab.datasets.i24.interchanges import (
    I24Excerpt,
    compute_i24motion_detector_count,
    compute_i24motion_excerpt,
    compute_i24motion_ramp_frame,
    read_i24motion_interchange_zones,
)
from trajlab.datasets.i24.lateral import (
    REFERENCE_TABLES,
    compute_i24motion_corrected_lateral,
    estimate_i24motion_lane_centres,
    estimate_i24motion_lateral_offsets,
    estimate_i24motion_window_state,
    read_i24motion_reference_table,
    read_i24motion_table,
    write_i24motion_table,
)
from trajlab.datasets.i24.preparation import (
    I24Preparation,
    compute_i24motion_edge_labels,
    compute_i24motion_point_lanes,
    compute_i24motion_traffic_state,
    detect_i24motion_duplicates,
    detect_i24motion_id_switch_suspects,
    detect_i24motion_median_side,
    detect_i24motion_off_band,
    detect_i24motion_off_coverage,
    detect_i24motion_off_mainline,
    detect_i24motion_other_carriageway,
    run_i24motion_preparation,
)
from trajlab.datasets.i24.ramps import RampLine, estimate_i24motion_ramp_line, project_i24motion_ramp
from trajlab.datasets.i24.runner import I24MotionOptions, I24MotionResult, run_i24motion
from trajlab.io.readers.i24_motion_day import (
    compute_i24motion_mm,
    compute_i24motion_pos_lon,
    read_i24motion_corridor,
    read_i24motion_day,
    read_i24motion_window,
    read_i24motion_zones,
)

__all__ = [
    "REFERENCE_TABLES",
    "I24Excerpt",
    "I24MotionOptions",
    "I24MotionResult",
    "I24Preparation",
    "RampLine",
    "compute_i24motion_corrected_lateral",
    "compute_i24motion_detector_count",
    "compute_i24motion_edge_labels",
    "compute_i24motion_excerpt",
    "compute_i24motion_mm",
    "compute_i24motion_point_lanes",
    "compute_i24motion_pos_lon",
    "compute_i24motion_ramp_frame",
    "compute_i24motion_traffic_state",
    "detect_i24motion_duplicates",
    "detect_i24motion_id_switch_suspects",
    "detect_i24motion_median_side",
    "detect_i24motion_off_band",
    "detect_i24motion_off_coverage",
    "detect_i24motion_off_mainline",
    "detect_i24motion_other_carriageway",
    "estimate_i24motion_lane_centres",
    "estimate_i24motion_lateral_offsets",
    "estimate_i24motion_ramp_line",
    "estimate_i24motion_window_state",
    "project_i24motion_ramp",
    "read_i24motion_corridor",
    "read_i24motion_day",
    "read_i24motion_interchange_zones",
    "read_i24motion_reference_table",
    "read_i24motion_table",
    "read_i24motion_window",
    "read_i24motion_zones",
    "run_i24motion",
    "run_i24motion_preparation",
    "write_i24motion_table",
]
