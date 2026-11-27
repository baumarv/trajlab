# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION preparation: other carriageway, off-band and median-side positions, duplicates, masks and labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.datasets import i24_synthetic as S
from trajlab import conventions as C
from trajlab.datasets import i24
from trajlab.datasets.i24.preparation import RAMP_MASK_MARGIN_M

pytest.importorskip("pyarrow")

T0 = pd.Timestamp("2022-11-22 07:30")
#: Lane width [m] of the synthetic lanes.
LANE_W = (S.LANE_Y_FT[-1] - S.LANE_Y_FT[0]) / 3.0 * S.FT
#: pos_lat [m] of the synthetic lane 1 (rightmost) and lane 4 without camera error.
LANE_ONE, LANE_FOUR = S.lane_pos_lat(S.LANE_Y_FT[3]), S.lane_pos_lat(S.LANE_Y_FT[0])


@pytest.fixture(scope="module")
def window_folder(tmp_path_factory):
    """The folder of the westbound window."""
    return S.write_window(tmp_path_factory.mktemp("i24_preparation"))


@pytest.fixture(scope="module")
def raw(window_folder):
    """The westbound window."""
    return i24.read_i24motion_window(window_folder, -1)


@pytest.fixture(scope="module")
def own_side(raw):
    """The westbound window without the fragments of the other carriageway (step 1 of the preparation)."""
    kept = raw[~i24.detect_i24motion_other_carriageway(raw).to_numpy()]
    kept.attrs = raw.attrs
    return kept


@pytest.fixture(scope="module")
def vehicle(window_folder):
    """Synthetic vehicle number per fragment id."""
    return S.vehicles(window_folder)


@pytest.fixture(scope="module")
def table():
    """The shipped westbound table of free flow."""
    return i24.read_i24motion_reference_table(-1, "free")


@pytest.fixture(scope="module")
def prepared(raw, table):
    """The prepared window (defaults)."""
    return i24.run_i24motion_preparation(raw, table)


@pytest.fixture(scope="module")
def masks():
    """``pos_lon`` ranges [m] of the ramp masks: the westbound zones widened by ``RAMP_MASK_MARGIN_M``."""
    zones = i24.read_i24motion_zones(-1).set_index("name")
    return {
        name: (z["lon_start"] - RAMP_MASK_MARGIN_M, z["lon_end"] + RAMP_MASK_MARGIN_M) for name, z in zones.iterrows()
    }


def _with_lateral(frame, rows, pos_lat):
    """Return a copy of ``frame`` with ``pos_lat`` of the boolean ``rows`` set to ``pos_lat``."""
    out = frame.copy()
    out.loc[rows, C.POS_LAT] = pos_lat
    out.attrs = frame.attrs
    return out


def _main_lane_rows(frame, vehicle, lon_range):
    """Return the rows of the first main-lane fragment inside ``lon_range`` (boolean array)."""
    main = frame[C.ID].map(vehicle) < S.RAMP_VEHICLES_FROM
    inside = frame[C.POS_LON].between(*lon_range)
    first = frame.loc[main & inside, C.ID].iloc[0]
    return ((frame[C.ID] == first) & inside).to_numpy()


def _fragment(fid, seconds, pos_lon, pos_lat, *, start=0.0, length=4.5, width=1.8, rate=10.0):
    """Return one fragment from ``start`` for ``seconds`` [s], positions as functions of the time since ``T0`` [s]."""
    t = np.arange(start, start + seconds, 1.0 / rate)
    return pd.DataFrame({C.ID: fid, C.TIME: T0 + pd.to_timedelta(t, unit="s"), C.POS_LON: pos_lon(t),
                         C.POS_LAT: pos_lat(t), C.LENGTH: length, C.WIDTH: width})  # fmt: skip


def test_other_carriageway_marks_the_whole_fragments_beyond_the_median(raw, vehicle):
    marked = i24.detect_i24motion_other_carriageway(raw)
    on_other_side = raw[C.ID].map(vehicle).between(S.OTHER_CARRIAGEWAY_FROM, S.EASTBOUND_FROM - 1)
    assert on_other_side.any()
    assert np.array_equal(marked.to_numpy(), on_other_side.to_numpy())


def test_other_carriageway_keeps_a_fragment_that_crosses_the_median_for_a_moment(raw):
    first = raw[C.ID] == raw[C.ID].iloc[0]
    drifting = raw.copy()
    drifting.loc[first[first].index[:20], "y_ft"] = -2.0
    drifting.attrs = raw.attrs
    assert not i24.detect_i24motion_other_carriageway(drifting)[first].any()


def test_off_band_marks_far_positions_outside_the_ramp_masks_only(own_side, vehicle, table, masks):
    between_masks = (masks["wb_HH_on_BR_off"][1] + 10.0, masks["wb_BR_on"][0] - 10.0)
    outside = _main_lane_rows(own_side, vehicle, between_masks)
    inside = _main_lane_rows(own_side, vehicle, (masks["wb_BR_on"][0] + 20.0, masks["wb_BR_on"][1] - 20.0))
    far_right = LANE_ONE - 0.5 * LANE_W - 2.5 * LANE_W
    shifted = _with_lateral(own_side, outside | inside, far_right)
    off = i24.detect_i24motion_off_band(shifted, table)
    assert off[outside].all()
    assert not off[inside].any()
    assert not off[~(outside | inside)].any()


def test_off_band_keeps_the_synthetic_window(own_side, table):
    assert not i24.detect_i24motion_off_band(own_side, table).any()


def test_median_side_marks_positions_beyond_the_edge_of_lane_four_only(prepared, vehicle, table):
    positions = prepared.positions
    rows = _main_lane_rows(positions, vehicle, (5700.0, 6300.0))
    beyond = _with_lateral(positions, rows, LANE_FOUR + 0.5 * LANE_W + 1.5 * LANE_W)
    assert np.array_equal(i24.detect_i24motion_median_side(beyond, table), rows)
    on_lane_four = _with_lateral(positions, rows, LANE_FOUR + 0.4 * LANE_W)
    assert not i24.detect_i24motion_median_side(on_lane_four, table).any()


def test_preparation_cuts_the_median_side_only_when_asked(raw, vehicle, table):
    rows = _main_lane_rows(raw, vehicle, (5700.0, 6300.0))
    beyond = _with_lateral(raw, rows, LANE_FOUR + 2.0 * LANE_W)
    cut = i24.run_i24motion_preparation(beyond, table)
    kept = i24.run_i24motion_preparation(beyond, table, median_cut=False)
    assert cut.counts["positions_median_side"] == rows.sum()
    assert len(kept.positions) - len(cut.positions) == rows.sum()


def test_preparation_removes_the_other_carriageway_and_corrects_the_lateral_positions(raw, prepared, vehicle):
    counts = prepared.counts
    assert counts["fragments"] == raw[C.ID].nunique() and counts["positions"] == len(raw)
    assert counts["fragments_other_carriageway"] == 2
    assert len(prepared.positions) == len(raw) - counts["positions_other_carriageway"]
    assert prepared.positions[C.ID].map(vehicle).lt(S.OTHER_CARRIAGEWAY_FROM).all()
    assert {"pos_lat_provider", "lane_pt"} <= set(prepared.positions.columns)
    assert prepared.positions["lane_pt"].between(0, 5).all()
    assert C.GEOMETRY not in prepared.positions
    assert prepared.positions.attrs["lateral_model"] == "surface"


def test_duplicate_is_found_and_kept_by_default(prepared, vehicle):
    pairs = prepared.duplicates
    duplicate = pairs[pairs["duplicate"]]
    assert len(duplicate) == 1 and prepared.counts["duplicate_pairs"] == 1
    pair = duplicate.iloc[0]
    assert vehicle[pair["longer"]] == vehicle[pair["shorter"]] == S.DUPLICATE_VEHICLE
    assert pair["state"] == "free"
    assert pair["shorter"] in set(prepared.positions[C.ID])


def test_duplicate_is_removed_only_when_asked(raw, prepared, table):
    removed = i24.run_i24motion_preparation(raw, table, remove_duplicates=True)
    shorter = prepared.duplicates.loc[prepared.duplicates["duplicate"], "shorter"].iloc[0]
    assert shorter not in set(removed.positions[C.ID])
    assert removed.counts["duplicate_fragments_removed"] == 1
    assert set(prepared.positions[C.ID]) - set(removed.positions[C.ID]) == {shorter}


def test_duplicates_leave_neighbours_in_the_next_lane():
    df = pd.concat(
        [
            _fragment(0, 10.0, lambda t: 20.0 * t, lambda t: 5.0 + 0 * t),
            _fragment(1, 8.0, lambda t: 0.3 + 20.0 * t, lambda t: 5.2 + 0 * t, start=1.0, length=4.7),  # same vehicle
            _fragment(2, 8.0, lambda t: 0.3 + 20.0 * t, lambda t: 5.0 + LANE_W + 0 * t, start=1.0),  # its neighbour
        ],
        ignore_index=True,
    )
    pairs = i24.detect_i24motion_duplicates(df, np.array([500.0]))
    duplicate = pairs[pairs["duplicate"]]
    assert list(zip(duplicate["longer"], duplicate["shorter"])) == [(0, 1)]
    assert duplicate["place"].tolist() == ["elsewhere"]


def test_off_mainline_marks_the_ramp_positions_in_the_zone_and_keeps_the_main_lanes(prepared, vehicle):
    positions = prepared.positions
    off = i24.detect_i24motion_off_mainline(positions).to_numpy()
    v = positions[C.ID].map(vehicle).to_numpy()
    mm = i24.compute_i24motion_mm(positions[C.POS_LON], -1)
    ramp = (v >= S.RAMP_VEHICLES_FROM) & (v < S.OTHER_CARRIAGEWAY_FROM)
    on_acceleration_lane = ramp & (mm < S.RAMP_GORE_MM - 0.005) & (mm > S.MERGE_FROM_MM)
    merged = ramp & (mm < S.MERGE_TO_MM - 0.01)
    assert not off[v < S.RAMP_VEHICLES_FROM].any()
    assert off[on_acceleration_lane].all()
    assert not off[merged].any()


def test_off_mainline_marks_a_detection_that_slides_across_lanes_as_a_whole(prepared):
    positions = pd.DataFrame(prepared.positions[[C.ID, C.TIME, C.POS_LON, C.POS_LAT]])
    sliding = _fragment(-1, 6.0, lambda t: 5800.0 + t, lambda t: LANE_ONE + 1.8 * t)
    frame = pd.concat([positions, sliding], ignore_index=True)
    frame.attrs = prepared.positions.attrs
    off = i24.detect_i24motion_off_mainline(frame).to_numpy()
    assert off[frame[C.ID] == -1].all()
    assert np.array_equal(off[: len(positions)], i24.detect_i24motion_off_mainline(prepared.positions).to_numpy())


def test_point_lanes_are_numbered_from_the_right(table):
    centre = table.pivot(index="lon", columns="lane", values="centre_m").loc[6005.0]
    width = (centre[4] - centre[1]) / 3.0
    positions = pd.DataFrame({C.POS_LON: 6005.0, C.POS_LAT: centre[1] + width * np.arange(-1, 5)})
    assert i24.compute_i24motion_point_lanes(positions, table).tolist() == [0, 1, 2, 3, 4, 5]


def test_traffic_state_bands():
    states = i24.compute_i24motion_traffic_state(np.array([0.0, 9.9, 10.0, 17.9, 18.0, 35.0, np.nan]))
    assert states.tolist() == ["congested", "congested", "transition", "transition", "free", "free", "free"]
    assert i24.compute_i24motion_traffic_state(5.0).tolist() == ["congested"]


def _edge_tracks():
    """Return a long fragment (10 s) with other lanes in its first and last second, and a short one (4 s)."""
    t_long = np.arange(0.0, 10.0, 0.1)
    lane_long = np.where(t_long < 1.0, 1, np.where(t_long > 9.0, 3, 2))
    t_short = np.arange(0.0, 4.0, 0.1)
    lane_short = np.where(t_short < 1.0, 1, 2)
    return pd.DataFrame(
        {
            C.ID: np.r_[np.zeros(len(t_long), int), np.ones(len(t_short), int)],
            C.TIME: T0 + pd.to_timedelta(np.r_[t_long, t_short], unit="s"),
            C.LANE_FIXED: np.r_[lane_long, lane_short],
            C.LANE: np.r_[lane_long, lane_short],
        }
    )


def test_edge_labels_take_the_interior_lane_in_the_first_and_last_two_seconds_of_long_fragments():
    tracks = _edge_tracks()
    out = i24.compute_i24motion_edge_labels(tracks)
    long = out[out[C.ID] == 0]
    since = (long[C.TIME] - T0).dt.total_seconds()
    assert (long[C.LANE_FIXED] == 2).all() and (long[C.LANE] == 2).all()
    assert np.array_equal(long["edge_settling"], (since < 2.0) | (since > 9.9 - 2.0))
    assert len(out) == len(tracks)


def test_edge_labels_leave_short_fragments():
    tracks = _edge_tracks()
    out = i24.compute_i24motion_edge_labels(tracks)
    short = out[out[C.ID] == 1]
    assert np.array_equal(short[C.LANE_FIXED], tracks.loc[tracks[C.ID] == 1, C.LANE_FIXED])
    assert not short["edge_settling"].any()


@pytest.mark.xfail(strict=True, reason="compute_i24motion_edge_labels gives an unassigned edge row (-1) the "
                   "interior lane, although its docstring says rows with lane -1 keep it")  # fmt: skip
def test_edge_labels_keep_an_unassigned_row():
    tracks = _edge_tracks()
    tracks.loc[0, [C.LANE_FIXED, C.LANE]] = C.UNASSIGNED_LANE
    out = i24.compute_i24motion_edge_labels(tracks)
    assert out.loc[0, C.LANE_FIXED] == C.UNASSIGNED_LANE


def test_off_coverage_marks_thin_end_sections_only():
    counts = [5, 100, 100, 3, 100, 100, 10]
    lon = np.concatenate([100.0 * k + np.linspace(0.0, 99.0, n) for k, n in enumerate(counts)])
    table = i24.detect_i24motion_off_coverage(pd.DataFrame({C.POS_LON: 1000.0 + lon}))
    assert table["lon_start"].tolist() == [1000.0 + 100.0 * k for k in range(len(counts))]
    assert table["n"].tolist() == counts
    assert table["off_coverage"].tolist() == [True, False, False, False, False, False, True]


def test_off_coverage_keeps_a_road_without_thin_ends():
    lon = np.linspace(0.0, 999.0, 1000)
    assert not i24.detect_i24motion_off_coverage(pd.DataFrame({C.POS_LON: lon}))["off_coverage"].any()


def test_id_switch_suspects_are_a_dimension_jump_and_a_lateral_sweep(table):
    steady = _fragment(0, 10.0, lambda t: 5700.0 + 20.0 * t, lambda t: LANE_ONE + 0 * t)
    jump = _fragment(1, 10.0, lambda t: 5700.0 + 20.0 * t, lambda t: LANE_ONE + LANE_W + 0 * t)
    jump.loc[jump.index[50:], C.LENGTH] = 6.0
    sweep = _fragment(2, 10.0, lambda t: 5700.0 + 20.0 * t, lambda t: LANE_ONE + 0.4 * LANE_W * t)
    suspects = i24.detect_i24motion_id_switch_suspects(pd.concat([steady, jump, sweep], ignore_index=True), table)
    assert suspects["id"].tolist() == [1, 2]
    assert suspects["dim_jump"].tolist() == [True, False]
    assert suspects["sweep"].tolist() == [False, True]
    assert (suspects["state"] == "free").all()


def test_id_switch_suspects_of_the_window_are_the_ramp_vehicles_sweeping_from_the_ramp_roadway(
    prepared, vehicle, table
):
    suspects = i24.detect_i24motion_id_switch_suspects(prepared.positions, table)
    ramp = set(prepared.positions.loc[prepared.positions[C.ID].map(vehicle).between(
        S.RAMP_VEHICLES_FROM, S.OTHER_CARRIAGEWAY_FROM - 1), C.ID])  # fmt: skip
    assert set(suspects["id"]) == ramp
    assert suspects["sweep"].all() and not suspects["dim_jump"].any()
