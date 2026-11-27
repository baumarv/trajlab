# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 03, road-edge alignment of the lateral positions (``docs/pipeline/03_alignment.md``).

Entry function: ``align_lateral_positions`` (parameters ``AlignmentParams``), in the module ``road_edge``, which
also holds the profile computation ``align_to_lower_bound``.
"""

from trajlab.processing.alignment.road_edge import AlignmentParams, AlignmentResult, align_lateral_positions

__all__ = ["AlignmentParams", "AlignmentResult", "align_lateral_positions"]
