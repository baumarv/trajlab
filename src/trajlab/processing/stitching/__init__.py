# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 04, stitching of fragmented tracks and imputation (``docs/pipeline/04_stitching_imputation.md``).

Entry functions: ``stitch_fragments`` (the cascade with ``PAPER_STAGES``, then the optional joint bridges) and
``impute_trajectories`` (re-grid and fill short gaps), both in the module ``cascade``. ``merge_local`` holds repair
tools outside the chain.
"""

from trajlab.processing.stitching.cascade import *  # noqa: F403 - the former module trajlab.processing.stitching

# private names used by scripts
from trajlab.processing.stitching.cascade import (
    _window_states,  # noqa: F401
    _fit_state,  # noqa: F401
    _hermite,  # noqa: F401
    _bridge_pair,  # noqa: F401
    _impute_single_vehicle,  # noqa: F401
)

# the public names of the star import above
__all__ = [
    "BRIDGE_COLUMNS",
    "IMPUTE_CONTINUOUS_COLUMNS",
    "PAPER_STAGES",
    "StitchingResult",
    "StitchingStage",
    "bridge_joints",
    "cascaded_stitching",
    "default_stages",
    "impute_trajectories",
    "overlap_stages",
    "stitch_fragments",
    "stitch_trajectories",
]
