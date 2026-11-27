# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Step 07, the lane-change event table and its attributes (``docs/pipeline/07_lane_change_detection.md``).

Entry function: ``add_event_neighbors`` (the neighbor attributes after the surroundings) in ``table``, which also
holds the road-end flag that ``assign_lanes`` sets.
"""

from trajlab.processing.events.table import add_event_neighbors

__all__ = ["add_event_neighbors"]
