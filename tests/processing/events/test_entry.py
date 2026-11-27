# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of the event table runs without a configuration."""

import pytest

from trajlab.processing.events import add_event_neighbors
from trajlab.processing.lane_changes import detect_lane_changes


def test_add_event_neighbors_without_config(synthetic_out):
    events = detect_lane_changes(synthetic_out)
    enriched = add_event_neighbors(events, synthetic_out)
    assert len(enriched) == len(events)
    assert {"id_front_lc", "clearance_front_end"} <= set(enriched.columns)
    assert "id_front_lc" not in events.columns  # the input is not modified


def test_add_event_neighbors_names_a_missing_column(synthetic_out):
    events = detect_lane_changes(synthetic_out)
    with pytest.raises(ValueError, match="add_event_neighbors requires column `datum`"):
        add_event_neighbors(events, synthetic_out.drop(columns="datum"))
