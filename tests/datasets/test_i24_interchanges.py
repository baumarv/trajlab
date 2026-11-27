# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION interchanges: the zone table, the excerpt around a zone, its ramp frame and the virtual detector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.datasets import i24_synthetic as S
from trajlab import conventions as C
from trajlab.datasets import i24
from trajlab.datasets.i24.interchanges import MARGIN_M

pytest.importorskip("pyarrow")

ZONE = "wb_BR_on"
T0 = pd.Timestamp("2022-11-22 07:30")


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    """The westbound window."""
    return i24.read_i24motion_window(S.write_window(tmp_path_factory.mktemp("i24_interchanges")), -1)


@pytest.fixture(scope="module")
def excerpt(raw):
    """The excerpt around the on-ramp zone."""
    return i24.compute_i24motion_excerpt(raw, ZONE)


@pytest.fixture(scope="module")
def ramp_frame(excerpt):
    """The excerpt in the ramp-aligned frame."""
    return i24.compute_i24motion_ramp_frame(excerpt)


def _crossing(fid, lane, start, pos_lon):
    """Return a track at 10 Hz from ``start`` [s after T0] for 10 s with ``pos_lon`` as a function of that time."""
    t = start + np.arange(0.0, 10.0, 0.1)
    return pd.DataFrame({"vehicle": fid, C.TIME: T0 + pd.to_timedelta(t, unit="s"), C.POS_LON: pos_lon(t - start),
                         "lane_pt": lane})  # fmt: skip


@pytest.mark.parametrize("direction", [1, -1])
def test_interchange_zones_hold_the_zones_of_the_site_file(direction):
    zones = i24.read_i24motion_interchange_zones(direction)
    assert zones[["name", "kind"]].equals(i24.read_i24motion_zones(direction)[["name", "kind"]])
    assert (zones["direction"] == ("eb" if direction > 0 else "wb")).all()
    assert np.allclose(zones["length_m"], zones["lon_end"] - zones["lon_start"]) and (zones["length_m"] > 0).all()


def test_interchange_zones_say_where_vehicles_enter_and_leave():
    zones = i24.read_i24motion_interchange_zones(-1).set_index("name")
    assert zones.loc["wb_BR_on", ["enters", "leaves"]].tolist() == [True, False]
    assert zones.loc["wb_HH_off", ["enters", "leaves"]].tolist() == [False, True]
    assert zones.loc["wb_HH_on_BR_off", ["enters", "leaves"]].tolist() == [True, True]


def test_excerpt_is_clipped_to_the_zone_plus_the_margin(excerpt):
    zone = i24.read_i24motion_interchange_zones(-1).set_index("name").loc[ZONE]
    lo, hi = zone["lon_start"] - MARGIN_M, zone["lon_end"] + MARGIN_M
    assert excerpt.provenance["lon_range_m"] == [lo, hi]
    assert excerpt.positions[C.POS_LON].between(lo, hi).all()
    assert excerpt.provenance["fragments"] == excerpt.positions[C.ID].nunique()
    assert excerpt.provenance["window_state"] == "free" and excerpt.provenance["table"] == "surface"
    assert excerpt.zone.name == ZONE


def test_excerpt_holds_the_positions_of_the_prepared_whole_window(raw, excerpt):
    whole = i24.run_i24motion_preparation(raw, i24.read_i24motion_reference_table(-1, "free")).positions
    lo, hi = excerpt.provenance["lon_range_m"]
    clipped = whole[whole[C.POS_LON].between(lo, hi)].reset_index(drop=True)
    pd.testing.assert_frame_equal(excerpt.positions, clipped)


def test_excerpt_names_the_zones_of_the_direction_for_an_unknown_zone(raw):
    with pytest.raises(KeyError, match="wb_BR_on"):
        i24.compute_i24motion_excerpt(raw, "eb_nowhere")


def test_ramp_frame_finds_the_gore_and_puts_the_ramp_on_lane_zero(ramp_frame):
    assert ramp_frame.provenance["gore_in_mm"] == pytest.approx(S.RAMP_GORE_MM, abs=0.01)
    assert ramp_frame.provenance["gore_out_mm"] is None
    assert ramp_frame.ramp is not None
    mapped = ramp_frame.positions[ramp_frame.positions["ramp_frame"]]
    assert len(mapped) > 0 and (mapped["lane_pt"] == 0).all()


def test_ramp_frame_keeps_the_rows_of_the_excerpt(excerpt, ramp_frame):
    assert len(ramp_frame.positions) == len(excerpt.positions)
    assert np.array_equal(ramp_frame.positions["pos_lon_mainline_frame"], excerpt.positions[C.POS_LON])


def _forward(s):
    """Return ``pos_lon`` [m] of a track at 10 m/s that passes 100 m after 5 s."""
    return 50.0 + 10.0 * s


def _jittering(s):
    """Return ``pos_lon`` [m] of a track that passes 100 m, steps back behind it at 6 s and passes it again."""
    return np.where(s < 6.0, _forward(s), 100.0 + np.where(s < 6.5, -0.5, 0.5))


def test_detector_counts_each_track_crossing_in_its_lanes_and_period_once():
    tracks = pd.concat(
        [
            _crossing(1, 2, 0.0, _forward),
            _crossing(2, 1, 0.0, _jittering),  # crosses, steps back and crosses again: once
            _crossing(3, 5, 0.0, _forward),  # left of lane 4
            _crossing(4, 2, 60.0, _forward),  # after the period
        ],
        ignore_index=True,
    )
    gap = _crossing(5, 2, 0.0, _forward)  # no positions for 6 s around the detector
    tracks = pd.concat([tracks, gap[(gap[C.POS_LON] < 70.0) | (gap[C.POS_LON] > 130.0)]], ignore_index=True)
    period = (T0, T0 + pd.Timedelta(seconds=30))
    count = i24.compute_i24motion_detector_count(tracks, 100.0, (1, 2, 3, 4), period=period, track="vehicle")
    assert count == 2


def test_detector_counts_the_fragments_crossing_ahead_of_the_zone(excerpt):
    positions = excerpt.positions
    lon = excerpt.provenance["lon_range_m"][0] + 100.0
    period = (positions[C.TIME].min(), positions[C.TIME].max() + pd.Timedelta(seconds=1))
    by_fragment = positions.groupby(C.ID)[C.POS_LON].agg(["min", "max"])
    expected = int(((by_fragment["min"] < lon) & (by_fragment["max"] >= lon)).sum())
    assert i24.compute_i24motion_detector_count(positions, lon, (1, 2, 3, 4), period=period) == expected
