# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION lateral correction: lane centres, camera breaks, the correction, the tables and the window state."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.datasets import i24_synthetic as S
from trajlab import conventions as C
from trajlab.datasets import i24
from trajlab.datasets.i24.lateral import CENTRE_BIN_M, CONGESTED_BELOW_KMH, JUMP_BREAK_M, LATERAL_MODELS

pytest.importorskip("pyarrow")

#: pos_lon [m] of the synthetic camera hand-overs.
HANDOVERS_LON = np.array([float(i24.compute_i24motion_pos_lon(mm, -1)) for mm in S.HANDOVER_MM])
#: pos_lat [m] of the synthetic lanes without camera error, lane 1 (rightmost) first.
LANES_LAT = np.array([S.lane_pos_lat(y) for y in S.LANE_Y_FT[::-1]])
LANE_COLUMNS = ["c1", "c2", "c3", "c4"]


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    """The westbound window without the fragments of the other carriageway."""
    window = i24.read_i24motion_window(S.write_window(tmp_path_factory.mktemp("i24_lateral")), -1)
    kept = window[~i24.detect_i24motion_other_carriageway(window).to_numpy()]
    kept.attrs = window.attrs
    return kept


@pytest.fixture(scope="module")
def offsets(raw):
    """The surface model estimated on the window."""
    return i24.estimate_i24motion_lateral_offsets(raw)


def _deviation_away_from_breaks(positions):
    """Return |lane centre - synthetic lane| [m] of the 20-m sections farther than 20 m from a hand-over."""
    centres = i24.estimate_i24motion_lane_centres(positions)
    away = np.abs(centres["lon"].to_numpy()[:, None] - HANDOVERS_LON[None, :]).min(axis=1) > 20.0
    deviation = (centres.loc[away, LANE_COLUMNS] - LANES_LAT).abs().to_numpy()
    return deviation[np.isfinite(deviation)]


def test_lane_centres_are_found_from_the_right_near_the_synthetic_lanes(raw):
    centres = i24.estimate_i24motion_lane_centres(raw)
    found = centres.dropna(subset=LANE_COLUMNS)
    assert len(found) >= 0.9 * len(centres)
    assert (np.diff(found[LANE_COLUMNS].to_numpy(), axis=1) > 0).all()  # lane 1 has the lowest pos_lat
    assert (found[LANE_COLUMNS] - LANES_LAT).abs().to_numpy().max() < S.DRIFT_M + 0.15
    assert (centres["lon"].diff().dropna() == CENTRE_BIN_M).all()


def test_lane_centres_need_enough_positions_per_section(raw):
    few = raw.iloc[::20]  # about 70 positions per section
    assert i24.estimate_i24motion_lane_centres(few)[LANE_COLUMNS].isna().all().all()


def test_offsets_break_at_every_camera_hand_over(offsets):
    breaks = np.asarray(offsets.attrs["handovers_lon"])
    assert np.abs(breaks[:, None] - HANDOVERS_LON[None, :]).min(axis=0).max() <= 20.0
    jumps = np.asarray(offsets.attrs["jump_breaks_lon"])
    assert len(jumps) == len(HANDOVERS_LON)  # the steps of 2 * DRIFT_M exceed JUMP_BREAK_M
    assert 2 * S.DRIFT_M > JUMP_BREAK_M


def test_offsets_hold_one_row_per_section_and_lane_with_the_model(offsets):
    assert offsets.attrs["model"] == "surface"
    assert offsets.groupby("lon")["lane"].apply(lambda lanes: lanes.tolist() == [1, 2, 3, 4]).all()
    assert np.allclose(offsets["mm"], i24.compute_i24motion_mm(offsets["lon"], -1))
    assert offsets["camera"].is_monotonic_increasing


def test_offsets_step_back_at_every_hand_over_like_the_saw_tooth(offsets):
    lane_one = offsets[offsets["lane"] == 1].set_index("lon")["offset_m"]
    for lon in HANDOVERS_LON:
        before = lane_one[(lane_one.index > lon - 30.0) & (lane_one.index < lon - 10.0)].mean()
        after = lane_one[(lane_one.index > lon + 10.0) & (lane_one.index < lon + 30.0)].mean()
        assert before - after > JUMP_BREAK_M  # the camera error rises within a section and steps back


@pytest.mark.parametrize("model", LATERAL_MODELS)
def test_every_model_gives_a_finite_correction(raw, model):
    table = i24.estimate_i24motion_lateral_offsets(raw, model=model)
    assert table.attrs["model"] == model and np.isfinite(table["offset_m"]).all()


def test_offsets_reject_an_unknown_model(raw):
    with pytest.raises(ValueError, match="model"):
        i24.estimate_i24motion_lateral_offsets(raw, model="spline")


def test_correction_removes_the_saw_tooth(raw, offsets):
    before = _deviation_away_from_breaks(raw)
    after = _deviation_away_from_breaks(i24.compute_i24motion_corrected_lateral(raw, offsets))
    assert np.percentile(before, 95) > 0.3
    assert np.percentile(after, 95) < 0.5 * np.percentile(before, 95)


def test_correction_keeps_the_provider_position_and_leaves_the_input(raw, offsets):
    lat = raw[C.POS_LAT].copy()
    corrected = i24.compute_i24motion_corrected_lateral(raw, offsets)
    pd.testing.assert_series_equal(raw[C.POS_LAT], lat)
    assert np.array_equal(corrected["pos_lat_provider"].to_numpy(), lat.to_numpy())
    assert corrected.attrs["lateral_model"] == "surface" and corrected.attrs["direction"] == -1


def test_table_round_trips_its_values_and_attrs_exactly(offsets, tmp_path):
    path = tmp_path / "lateral.csv"
    i24.write_i24motion_table(offsets, path)
    back = i24.read_i24motion_table(path)
    pd.testing.assert_frame_equal(back, offsets, check_exact=True, check_dtype=False)
    assert back.attrs == offsets.attrs


@pytest.mark.xfail(
    strict=True,
    reason="read_i24motion_table reads float columns whose values are whole numbers (lon on a 10-m grid) as int64",
)
def test_table_round_trips_its_dtypes(offsets, tmp_path):
    path = tmp_path / "lateral.csv"
    i24.write_i24motion_table(offsets, path)
    assert i24.read_i24motion_table(path).dtypes.equals(offsets.dtypes)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("state", ["congested", "free"])
def test_reference_tables_load_for_both_directions_and_states(direction, state):
    table = i24.read_i24motion_reference_table(direction, state)
    assert table.attrs["model"] == "surface" and table.attrs["handovers_lon"]
    assert set(table["lane"]) == {1, 2, 3, 4}
    assert np.isfinite(table["offset_m"]).all()


def test_reference_tables_differ_by_state_westbound_only():
    wb = [i24.read_i24motion_reference_table(-1, s) for s in ("congested", "free")]
    eb = [i24.read_i24motion_reference_table(1, s) for s in ("congested", "free")]
    assert not wb[0].equals(wb[1])
    pd.testing.assert_frame_equal(eb[0], eb[1])
    assert set(i24.REFERENCE_TABLES) == {(-1, "congested"), (-1, "free"), (1, "free")}


@pytest.mark.parametrize(("direction", "state"), [(0, "free"), (-1, "jam"), (1, None)])
def test_reference_table_rejects_bad_arguments(direction, state):
    with pytest.raises(ValueError):
        i24.read_i24motion_reference_table(direction, state)


def test_window_state_is_free_at_free_flow_speed(raw):
    state, median_kmh = i24.estimate_i24motion_window_state(raw)
    assert state == "free"
    assert median_kmh == pytest.approx(S.SPEED_FT_S * S.FT * 3.6, rel=0.02)


def test_window_state_is_congested_when_the_same_vehicles_drive_slower(raw):
    t0 = raw[C.TIME].min()
    slowed = raw.assign(**{C.TIME: t0 + (raw[C.TIME] - t0) * 5})
    state, median_kmh = i24.estimate_i24motion_window_state(slowed)
    assert state == "congested" and median_kmh < CONGESTED_BELOW_KMH
