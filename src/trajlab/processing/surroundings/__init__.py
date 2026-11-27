# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 10, output grid and surroundings (``docs/pipeline/10_output_grid_surroundings.md``).

Entry functions in run order: ``resample_tracks`` (the common output grid, module ``resampling``; off in the preset
``drone_hgv_paper``) and ``compute_surroundings`` (the six surrounding vehicles, defined in
``trajlab.analysis.interactions.surroundings``). The platoon consistency of Montanino & Punzo runs after them
(``trajlab.processing.kinematics.platoon.enforce_platoon_consistency``).
"""

from trajlab.analysis.interactions.surroundings import compute_surroundings
from trajlab.processing.surroundings.resampling import ResamplingResult, resample_tracks

__all__ = ["ResamplingResult", "compute_surroundings", "resample_tracks"]
