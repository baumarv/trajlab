# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 05, kinematic reconstruction and platoon consistency (``docs/pipeline/05_kinematics.md``).

Entry function: ``reconstruct_kinematics`` (parameters ``KinematicsParams``) in ``track_reconstruction``. Modules in
run order: ``spatial_correction`` (optional), ``savgol`` and ``montanino_punzo`` (or ``filters``), ``track_ends``;
``platoon`` runs after the surroundings of step 10.
"""

from trajlab.processing.kinematics.filters import *  # noqa: F403 - the former module trajlab.processing.reconstruction
from trajlab.processing.kinematics.filters import _diff_matrix, _params_for_speed  # noqa: F401 - private names used by scripts

from trajlab.processing.kinematics.track_ends import trim_track_ends, trim_track_ends_fixed
from trajlab.processing.kinematics.track_reconstruction import (
    KinematicsParams,
    KinematicsResult,
    reconstruct_kinematics,
)

# the public names of the star import above and the entry function
__all__ = [
    "KinematicsParams",
    "KinematicsResult",
    "compute_reconstruction_flags",
    "hampel",
    "kalman_rts",
    "reconstruct_grid",
    "reconstruct_kinematics",
    "track_kinematics",
    "trim_track_ends",
    "trim_track_ends_fixed",
    "tv_smooth",
    "validate_reconstruction_spec",
]
