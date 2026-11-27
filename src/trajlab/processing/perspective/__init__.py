# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 02, perspective correction of tall vehicles (``docs/pipeline/02_perspective_correction.md``).

Entry function: ``correct_perspective`` (parameters ``PerspectiveParams``) in ``hgv_offsets``. Methods:
``view_offsets`` (one empirical HGV offset per camera view, with the view boundaries of ``views``), the class
offsets and the geometric model of ``correction`` and ``model``, the joint estimate of ``joint_offset``.
"""

from trajlab.processing.perspective.hgv_offsets import (
    PerspectiveParams,
    PerspectiveResult,
    correct_perspective,
    diagnostic_lane_labels,
)

__all__ = ["PerspectiveParams", "PerspectiveResult", "correct_perspective", "diagnostic_lane_labels"]
