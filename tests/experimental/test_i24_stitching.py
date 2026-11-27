# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Experimental I-24 MOTION stitching: parameter sets, links at the camera hand-over, bridges and low-speed links."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.datasets import i24_synthetic as S
from trajlab import conventions as C
from trajlab.datasets import i24
from trajlab.experimental.i24_stitching import (
    LOW_SPEED_LINK_MPS,
    I24StitchParams,
    compute_i24motion_bridges,
    detect_i24motion_low_speed_links,
    read_i24motion_stitch_params,
    stitch_i24motion,
)

pytest.importorskip("pyarrow")

T0 = pd.Timestamp("2022-11-22 07:30")


@pytest.fixture(scope="module")
def window_folder(tmp_path_factory):
    """The folder of the westbound window."""
    return S.write_window(tmp_path_factory.mktemp("i24_stitching"))


@pytest.fixture(scope="module")
def vehicle(window_folder):
    """Synthetic vehicle number per fragment id."""
    return S.vehicles(window_folder)


@pytest.fixture(scope="module")
def prepared(window_folder):
    """The westbound window prepared with a table estimated on it (the shipped one does not know its cameras)."""
    raw = i24.read_i24motion_window(window_folder, -1)
    own_side = raw[~i24.detect_i24motion_other_carriageway(raw).to_numpy()]
    own_side.attrs = raw.attrs
    return i24.run_i24motion_preparation(raw, i24.estimate_i24motion_lateral_offsets(own_side)).positions


@pytest.fixture(scope="module")
def stitched(prepared):
    """The stitched window."""
    return stitch_i24motion(prepared)


@pytest.fixture(scope="module")
def split_vehicles(prepared, vehicle):
    """Fragment ids per synthetic vehicle delivered as two fragments at the hand-over (both in the window)."""
    fragments = pd.Series(prepared[C.ID].unique())
    by_vehicle = fragments.groupby(fragments.map(vehicle)).apply(list)
    return by_vehicle[(by_vehicle.str.len() == 2) & (by_vehicle.index != S.DUPLICATE_VEHICLE)]


def _segment(fid, vehicle_id, start, seconds, pos_lon, speed):
    """Return one fragment of a stitched vehicle at 25 Hz from ``start`` [s after T0], ``speed`` [m/s]."""
    t = start + np.arange(0.0, seconds, 0.04)
    return pd.DataFrame({C.ID: vehicle_id, "fragment_id": fid, C.TIME: T0 + pd.to_timedelta(t, unit="s"),
                         C.POS_LON: pos_lon + speed * (t - start)})  # fmt: skip


@pytest.mark.parametrize("direction", [1, -1])
def test_shipped_parameters_load_for_both_directions(direction):
    params = read_i24motion_stitch_params(direction)
    assert isinstance(params, I24StitchParams)
    assert params.max_gap_sec > 0 and params.overlap_offsets
    assert set(params.envelopes) == {"congested", "transition", "free"}


def test_parameters_round_trip_through_a_parameter_file(tmp_path):
    shipped = {key: read_i24motion_stitch_params(d) for key, d in (("eb", 1), ("wb", -1))}
    path = tmp_path / "params.json"
    path.write_text(json.dumps({key: json.loads(p.to_json()) for key, p in shipped.items()}), encoding="utf-8")
    assert read_i24motion_stitch_params(-1, path) == shipped["wb"]
    assert read_i24motion_stitch_params(1, path) == shipped["eb"]


def test_parameters_reject_an_unknown_direction():
    with pytest.raises(ValueError, match="direction"):
        read_i24motion_stitch_params(0)


def test_stitching_links_the_two_fragments_of_every_split_vehicle(stitched, split_vehicles):
    assert len(split_vehicles) >= 15
    linked = stitched.positions.groupby("fragment_id")[C.ID].first()
    for fragments in split_vehicles:
        assert linked[fragments[0]] == linked[fragments[1]]


def test_stitching_never_joins_two_vehicles(stitched, vehicle):
    linked = stitched.positions.groupby("fragment_id")[C.ID].first()
    assert linked.index.map(vehicle).to_series().groupby(linked.to_numpy()).nunique().max() == 1


def test_links_carry_their_stage_and_join_fragments_of_one_vehicle(stitched, split_vehicles, vehicle):
    links = stitched.links
    assert {"tail", "head", "stage", "linked", "cost"} <= set(links.columns)
    made = links[links["linked"]]
    assert len(made) == len(split_vehicles)
    assert (made["tail"].map(vehicle) == made["head"].map(vehicle)).all()
    assert (made["stage"] > 0).all()  # a gap of 0.4 s: linked by a gap stage, not by the overlap stage (0)


def test_stitching_keeps_every_position_and_the_input(prepared, stitched):
    before = prepared.copy()
    out = stitch_i24motion(prepared, read_i24motion_stitch_params(-1))
    pd.testing.assert_frame_equal(prepared, before)
    assert len(out.positions) == len(prepared)
    assert sorted(out.positions["fragment_id"]) == sorted(prepared[C.ID])
    assert out.positions.equals(stitched.positions)
    assert out.positions[[C.ID, C.TIME]].apply(tuple, axis=1).is_monotonic_increasing


def test_bridges_fill_each_gap_and_flag_the_joint(stitched):
    bridged = compute_i24motion_bridges(stitched.positions)
    joints = int(stitched.links["linked"].sum())
    assert bridged["stitch_joint"].sum() == joints and bridged["is_bridge"].any()
    assert (bridged.groupby(C.ID)[C.TIME].diff().dropna() > pd.Timedelta(0)).all()
    for vehicle_id, track in bridged[bridged["is_bridge"]].groupby(C.ID):
        real = bridged[(bridged[C.ID] == vehicle_id) & ~bridged["is_bridge"]]
        fragments = real.groupby("fragment_id")[C.TIME].agg(["min", "max"]).sort_values("min")
        assert fragments["max"].iloc[0] < track[C.TIME].min() and track[C.TIME].max() < fragments["min"].iloc[1]
        steps = track[C.POS_LON].diff().dropna()
        assert (steps > 0).all() and steps.max() < 2.0  # about 1 m per 25-Hz frame at free-flow speed


def test_bridges_leave_a_frame_without_links(prepared):
    unlinked = prepared.assign(fragment_id=prepared[C.ID])
    bridged = compute_i24motion_bridges(unlinked)
    assert len(bridged) == len(prepared)
    assert not bridged["is_bridge"].any() and not bridged["stitch_joint"].any()


def test_low_speed_links_flag_a_slow_tail_only():
    frame = pd.concat(
        [
            _segment(10, 1, 0.0, 5.0, 0.0, 3.0),  # slow tail
            _segment(11, 1, 5.5, 5.0, 16.5, 3.0),
            _segment(20, 2, 0.0, 5.0, 0.0, 20.0),  # fast tail
            _segment(21, 2, 5.5, 5.0, 110.0, 20.0),
            _segment(30, 3, 0.0, 5.0, 50.0, 20.0),  # a single fragment: no link
        ],
        ignore_index=True,
    )
    links = detect_i24motion_low_speed_links(frame)
    assert links["tail"].tolist() == [10, 20] and links[C.ID].tolist() == [1, 2]
    assert links["tail_speed"].to_numpy() == pytest.approx([3.0, 20.0])
    assert links["low_speed_link"].tolist() == [True, False]
    assert 3.0 < LOW_SPEED_LINK_MPS < 20.0
