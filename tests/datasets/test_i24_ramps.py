# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION ramps: the ramp line traced through the on-ramp's positions, and the projection onto it."""

from __future__ import annotations

import numpy as np
import pytest

from tests.datasets import i24_synthetic as S
from trajlab import conventions as C
from trajlab.datasets import i24
from trajlab.datasets.i24.interchanges import RAMP_SEEN_M
from trajlab.datasets.i24.ramps import BLEND_M, LINE_STEP_M

pytest.importorskip("pyarrow")

#: pos_lon [m] of the synthetic gore of the on-ramp.
GORE_LON = float(i24.compute_i24motion_pos_lon(S.RAMP_GORE_MM, -1))


@pytest.fixture(scope="module")
def window_folder(tmp_path_factory):
    """The folder of the westbound window."""
    return S.write_window(tmp_path_factory.mktemp("i24_ramps"))


@pytest.fixture(scope="module")
def table():
    """The shipped westbound table of free flow."""
    return i24.read_i24motion_reference_table(-1, "free")


@pytest.fixture(scope="module")
def positions(window_folder, table):
    """The prepared westbound window."""
    return i24.run_i24motion_preparation(i24.read_i24motion_window(window_folder, -1), table).positions


@pytest.fixture(scope="module")
def is_ramp_vehicle(window_folder, positions):
    """Whether each prepared position belongs to a vehicle from the on-ramp."""
    vehicle = positions[C.ID].map(S.vehicles(window_folder))
    return vehicle.between(S.RAMP_VEHICLES_FROM, S.OTHER_CARRIAGEWAY_FROM - 1).to_numpy()


@pytest.fixture(scope="module")
def zone_range():
    """``pos_lon`` range [m] of the zone ``wb_BR_on`` widened by ``RAMP_SEEN_M``."""
    zone = i24.read_i24motion_zones(-1).set_index("name").loc["wb_BR_on"]
    return zone["lon_start"] - RAMP_SEEN_M, zone["lon_end"] + RAMP_SEEN_M


@pytest.fixture(scope="module")
def ramp(positions, table, zone_range):
    """The ramp line of the on-ramp."""
    return i24.estimate_i24motion_ramp_line(positions, table, zone_range, enters=True, leaves=False)


@pytest.fixture(scope="module")
def projected(positions, ramp, table):
    """The prepared positions projected onto the ramp line."""
    return i24.project_i24motion_ramp(positions, ramp, table)


def test_ramp_line_reaches_the_acceleration_lane_at_the_gore(ramp):
    assert ramp.gore_in == pytest.approx(GORE_LON, abs=15.0)
    assert np.isnan(ramp.gore_out)  # an on-ramp: no exit gore looked for


def test_ramp_line_runs_right_of_the_acceleration_lane_before_the_gore(ramp):
    seen = ramp.line[ramp.line["observed"]]
    before = seen[seen["lon"] < ramp.gore_in - 20.0]
    assert len(before) >= 5
    assert (before["d"] < before["aux_centre"] - 0.5).all()
    assert before["d"].is_monotonic_increasing  # the ramp roadway converges on the acceleration lane


def test_ramp_line_without_ramp_traffic_raises(positions, table):
    with pytest.raises(ValueError, match="not in the view"):
        i24.estimate_i24motion_ramp_line(positions, table, (5720.0, 5840.0), enters=True, leaves=False)


def test_projection_maps_only_ramp_positions_before_the_gore(projected, is_ramp_vehicle, ramp):
    mapped = projected["ramp_frame"].to_numpy()
    assert mapped[is_ramp_vehicle].any()
    assert not mapped[~is_ramp_vehicle].any()
    assert (projected.loc[mapped, "pos_lon_mainline_frame"] < ramp.gore_in + LINE_STEP_M).all()


def test_projection_keeps_the_main_lanes_and_the_mainline_frame(positions, projected, is_ramp_vehicle):
    main = ~is_ramp_vehicle
    assert np.array_equal(projected.loc[main, C.POS_LON], positions.loc[main, C.POS_LON])
    assert np.array_equal(projected.loc[main, C.POS_LAT], positions.loc[main, C.POS_LAT])
    assert np.array_equal(projected["pos_lon_mainline_frame"], positions[C.POS_LON])
    assert np.array_equal(projected["pos_lat_mainline_frame"], positions[C.POS_LAT])


def test_projection_gives_every_ramp_vehicle_one_continuous_pos_lon(projected, is_ramp_vehicle):
    ramp_rows = projected[is_ramp_vehicle].sort_values([C.ID, C.TIME])
    step = ramp_rows.groupby(C.ID)[C.POS_LON].diff().dropna()
    per_frame = S.SPEED_FT_S * S.FT / S.FPS
    assert (step >= 0.0).all()
    assert step.max() < per_frame + LINE_STEP_M


def test_projection_puts_the_ramp_roadway_on_the_acceleration_lane(projected, ramp, is_ramp_vehicle):
    far = is_ramp_vehicle & projected["ramp_frame"].to_numpy()
    far &= (projected["pos_lon_mainline_frame"] < ramp.gore_in - BLEND_M - 5.0).to_numpy()
    aux = np.interp(projected.loc[far, C.POS_LON], ramp.line["lon"], ramp.line["aux_centre"])
    before = np.abs(projected.loc[far, "pos_lat_mainline_frame"] - aux)
    after = np.abs(projected.loc[far, C.POS_LAT] - aux)
    assert far.sum() > 100
    assert np.percentile(before, 95) > 2.0
    assert np.percentile(after, 95) < 1.0


def test_projection_moves_pos_lon_smoothly_and_monotonously_on_the_ramp(projected, is_ramp_vehicle):
    mapped = projected[is_ramp_vehicle & projected["ramp_frame"].to_numpy()].sort_values([C.ID, C.TIME])
    step = mapped.groupby(C.ID)[C.POS_LON].diff().dropna()
    per_frame = S.SPEED_FT_S * S.FT / S.FPS
    assert (step > 0.0).all()
    assert (step - per_frame).abs().max() < 0.3 * per_frame  # no steps of the line resolution
