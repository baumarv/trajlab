# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 01, reference line and Frenet projection (``docs/pipeline/01_reference_line_projection.md``).

Entry function: ``project_to_reference_line``. Modules in run order: ``reference_line`` (estimate the line before
the step), ``projection`` (the projection and the end clamp); ``road_reference`` holds the geometry of a road
reference used by the analyses.
"""

from trajlab.processing.reference_line.projection import project_to_reference_line

__all__ = ["project_to_reference_line"]
