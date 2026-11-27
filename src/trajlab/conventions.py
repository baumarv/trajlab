# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Column names, lane IDs, sign conventions and units of the pipeline.

Conventions:

=====================  ========================================================
Topic                  Convention
=====================  ========================================================
Longitudinal sign      ``pos_lon`` increases in the direction of travel. Step 1
                       guarantees this whatever direction the reference line
                       was digitised in.
Lateral sign           ``pos_lat > 0`` is left of the direction of travel. This
                       holds because of the longitudinal normalisation.
Lane IDs               ``0`` = auxiliary lane (on/off-ramp, acceleration or
                       deceleration lane). ``1`` = rightmost lane of the main
                       carriageway. IDs increase to the left. ``-1`` =
                       unassigned.
Neighbours             ``*_left`` = lane + 1, ``*_right`` = lane - 1. Vehicles
                       in lane 1 see lane-0 vehicles as their right neighbours
                       (merge interactions). An adjacent-lane vehicle exactly
                       side by side (within 1 mm) is a rear neighbour.
Lane-change direction  ``lc_direction = +1`` / ``"left"`` means towards a higher
                       lane ID (increasing ``pos_lat``); ``-1`` / ``"right"``
                       the opposite. A merge from lane 0 to lane 1 is a left
                       lane change.
Output rate            The final output is on a common grid ``t0 + k / rate``
                       (10 Hz by default, same ``t0`` for all vehicles). Steps
                       1-5 run at the native frame rate.
Inputs                 No public function mutates its input.
=====================  ========================================================

Units: speeds in km/h, accelerations in m/s^2, distances and positions in m,
times in s.
"""

from __future__ import annotations

import math

# -----------------------------------------------------------------------------
# Column names
# -----------------------------------------------------------------------------
ID = "id"
TIME = "datum"
GEOMETRY = "geometry"
UTM_X = "utm_x"
UTM_Y = "utm_y"
CLASS = "class"
LENGTH = "length"
ORIENTATION = "orientation"
#: Reader output: vehicle width [m], the dataset's own class label, the lane ground truth in the lane-ID
#: convention below and the dataset's own lane ID (``trajlab.io.readers``).
WIDTH = "width"
CLASS_PROVIDER = "class_provider"
LANE_GT = "lane_gt"
LANE_PROVIDER = "lane_provider"

POS_LON = "pos_lon"
POS_LAT = "pos_lat"
POS_LON_REF = "pos_lon_ref"
REF_LINE_REVERSED = "ref_line_reversed"
POS_LAT_RAW = "pos_lat_raw"
Y_CORRECTION = "y_correction"

SPEED = "speed"
ACCELERATION = "acceleration"

LANE = "lane"
LANE_FIXED = "lane_fixed"
IS_CHANGING_LANE = "is_changing_lane"
IS_LATERAL_EXCURSION = "is_lateral_excursion"
#: Event-table flag: crossing within ``lane_change.edge_buffer_m`` of either road end.
NEAR_ROAD_END = "near_road_end"
LANE_CONFLICT_RESOLVED = "lane_conflict_resolved"
#: Step 5 labels before the cross-vehicle conflict resolution (``lanes.keep_unresolved_lane``).
LANE_FIXED_UNRESOLVED = "lane_fixed_unresolved"
IS_IMPUTED = "is_imputed"
#: True for samples changed by Step 1 or Step 3 of the Montanino & Punzo
#: reconstruction (kinematics.method = "montanino_punzo" only).
MP_RECONSTRUCTED = "mp_reconstructed"
#: Row lies on a lane whose spatially fixed position error was removed (``processing.spatial_correction``).
SPATIAL_CORRECTED = "spatial_corrected"
#: ``kinematics.reconstruction`` only: the vehicle's median speed lies in a band in which the reconstruction passed
#: the counter-check, and the row lies within the mandatory edge exclusion of its track ends.
RECON_ADMISSIBLE = "recon_admissible"
RECON_EDGE = "recon_edge"
#: HMM lane assignment (lanes.assignment_method = "hmm"): posterior of the
#: decoded lane and its lead over the second most probable lane (0-1).
LANE_CONFIDENCE = "lane_confidence"
LANE_POSTERIOR_MARGIN = "lane_posterior_margin"
#: HMM feasibility: two tracks that overlap in one lane for a long time,
#: both confidently and laterally coincident (probably the same vehicle), and
#: rows whose space-time conflict could not be resolved.
SUSPECTED_DUPLICATE_TRACK = "suspected_duplicate_track"
LANE_CONFLICT_UNRESOLVED = "lane_conflict_unresolved"

#: The six surrounding positions; each yields ``id_``, ``headway_``,
#: ``clearance_`` and ``rel_speed_`` columns.
NEIGHBOUR_POSITIONS = ("front", "rear", "front_left", "rear_left", "front_right", "rear_right")

#: The four metrics per surrounding position: neighbour ID, centre-to-centre
#: distance (m), bumper-to-bumper distance (m), neighbour speed minus own
#: speed (km/h).
NEIGHBOUR_METRICS = ("id", "headway", "clearance", "rel_speed")


def neighbour_column(metric: str, position: str) -> str:
    """Return the column name of a neighbour metric, e.g. for ``("clearance", "front_left")``.

    Args:
        metric: One of ``NEIGHBOUR_METRICS``.
        position: One of ``NEIGHBOUR_POSITIONS``.

    Returns:
        The column name ``"<metric>_<position>"``.

    Raises:
        ValueError: If ``metric`` or ``position`` is unknown.
    """
    if metric not in NEIGHBOUR_METRICS or position not in NEIGHBOUR_POSITIONS:
        raise ValueError(f"unknown neighbour column {metric!r}, {position!r}")
    return f"{metric}_{position}"


ID_FRONT = "id_front"
ID_REAR = "id_rear"
ID_FRONT_LEFT = "id_front_left"
ID_REAR_LEFT = "id_rear_left"
ID_FRONT_RIGHT = "id_front_right"
ID_REAR_RIGHT = "id_rear_right"
HEADWAY_FRONT = "headway_front"
HEADWAY_REAR = "headway_rear"
HEADWAY_FRONT_LEFT = "headway_front_left"
HEADWAY_REAR_LEFT = "headway_rear_left"
HEADWAY_FRONT_RIGHT = "headway_front_right"
HEADWAY_REAR_RIGHT = "headway_rear_right"
CLEARANCE_FRONT = "clearance_front"
CLEARANCE_REAR = "clearance_rear"
CLEARANCE_FRONT_LEFT = "clearance_front_left"
CLEARANCE_REAR_LEFT = "clearance_rear_left"
CLEARANCE_FRONT_RIGHT = "clearance_front_right"
CLEARANCE_REAR_RIGHT = "clearance_rear_right"
REL_SPEED_FRONT = "rel_speed_front"
REL_SPEED_REAR = "rel_speed_rear"
REL_SPEED_FRONT_LEFT = "rel_speed_front_left"
REL_SPEED_REAR_LEFT = "rel_speed_rear_left"
REL_SPEED_FRONT_RIGHT = "rel_speed_front_right"
REL_SPEED_REAR_RIGHT = "rel_speed_rear_right"

# -----------------------------------------------------------------------------
# Lane IDs and sides
# -----------------------------------------------------------------------------
AUX_LANE = 0
FIRST_MAIN_LANE = 1
UNASSIGNED_LANE = -1

#: Lane-ID offset of the left / right neighbour lane.
LEFT_LANE_OFFSET = 1
RIGHT_LANE_OFFSET = -1

#: Tie rule for neighbours: a vehicle in an adjacent lane whose pos_lon differs
#: from the subject's by at most this many metres (exactly side by side) is a
#: *rear* neighbour, never a front one; its clearance_rear_* is then negative.
#: Same-lane ties are conflicts and are not neighbours. Default of
#: SurroundingsConfig.tie_tolerance_m.
SIDE_BY_SIDE_TOLERANCE_M = 1e-3

#: ``lc_direction`` values.
LC_LEFT = 1
LC_RIGHT = -1

#: Sign of ``pos_lat`` on the left of the direction of travel.
LATERAL_LEFT_SIGN = 1

# -----------------------------------------------------------------------------
# Units
# -----------------------------------------------------------------------------
SPEED_UNIT = "km/h"
ACCELERATION_UNIT = "m/s^2"
DISTANCE_UNIT = "m"
#: Conversion factor [km/h per m/s]: ``v_kmh = v_mps * KMH_PER_MPS``, ``v_mps = v_kmh / KMH_PER_MPS``.
KMH_PER_MPS = 3.6
#: Nanoseconds per second: ``t_s = t_ns / NS_PER_S``.
NS_PER_S = 1e9
#: Step [s] of the default 10 Hz output grid (``resampling.rate_hz``).
OUTPUT_STEP_S = 0.1
DEFAULT_VEHICLE_LENGTH_M = 4.5

#: Default width T in seconds of the symmetric exponential kernel (SEWMA) of
#: the lane-change detector (Thiemann, Treiber & Kesting 2008): the width that
#: the former per-sample factor alpha = 0.9 had at 30 Hz, -(1/30) / ln(0.9).
SEWMA_WIDTH_DEFAULT_SEC = -(1.0 / 30.0) / math.log(0.9)  # 0.3164 s
