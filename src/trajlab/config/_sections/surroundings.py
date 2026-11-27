# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``surroundings``: Step 6, the surrounding vehicles."""

from __future__ import annotations

from dataclasses import dataclass

from trajlab import conventions as C


@dataclass
class SurroundingsConfig:
    """Step 6: surrounding vehicles.

    Attributes:
        enabled: Run the step. Defaults to True.
        default_vehicle_length_m: Vehicle length in meters used when the input has no ``length`` column. Defaults to 4.5
            m.
        tie_tolerance_m: Longitudinal distance in meters up to which an adjacent-lane vehicle counts as exactly side by
            side; such a vehicle is a rear neighbor (negative clearance), never a front one. Defaults to 1e-3 m.
    """

    enabled: bool = True
    default_vehicle_length_m: float = C.DEFAULT_VEHICLE_LENGTH_M
    tie_tolerance_m: float = C.SIDE_BY_SIDE_TOLERANCE_M
