# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Experimental: the API may change. Stitching of the I-24 MOTION fragments with the parameter set N2v3_K.

The state of the experiment (methods, variants and their measures, what did not help, the upper bound, open problems)
is on the documentation page ``docs/experimental/i24_stitching.md``; ``stitching`` holds the code.
"""

from trajlab.experimental.i24_stitching.stitching import (
    CLASS_COST_MAX_DL_M,
    LOW_SPEED_LINK_MPS,
    STITCH_COLUMNS,
    I24StitchParams,
    I24Stitching,
    compute_i24motion_bridges,
    detect_i24motion_low_speed_links,
    read_i24motion_stitch_params,
    stitch_i24motion,
)

__all__ = [
    "CLASS_COST_MAX_DL_M",
    "LOW_SPEED_LINK_MPS",
    "STITCH_COLUMNS",
    "I24StitchParams",
    "I24Stitching",
    "compute_i24motion_bridges",
    "detect_i24motion_low_speed_links",
    "read_i24motion_stitch_params",
    "stitch_i24motion",
]
