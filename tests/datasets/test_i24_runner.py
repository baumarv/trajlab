# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION runner: one window from the provider's fragments to lanes on the main carriageway."""

from __future__ import annotations

import pytest

import trajlab
from tests.datasets import i24_synthetic as S
from trajlab import conventions as C
from trajlab.datasets import i24
from trajlab.datasets.i24.runner import OFF_MAINLINE

pytest.importorskip("pyarrow")

#: One minute of the synthetic day: enough for the lane geometry, short for the pipeline.
START, END = "2022-11-22 07:30:30", "2022-11-22 07:31:30"


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    """One westbound minute."""
    return i24.read_i24motion_window(S.write_window(tmp_path_factory.mktemp("i24_runner"), START, END), -1)


@pytest.fixture(scope="module")
def fragments(window):
    """The run on the provider's fragments, in one chunk."""
    return i24.run_i24motion(window, "i24_motion", options=i24.I24MotionOptions(chunk_minutes=None))


@pytest.fixture(scope="module")
def stitched(window):
    """The run with the experimental stitching, in one chunk."""
    options = i24.I24MotionOptions(stitching="experimental", chunk_minutes=None)
    return i24.run_i24motion(window, "i24_motion", options=options)


def test_run_gives_tracks_with_the_settling_labels_the_off_mainline_positions_and_mile_markers(fragments):
    tracks = fragments.tracks
    assert {"edge_settling", OFF_MAINLINE, "off_coverage", "mm"} <= set(tracks.columns)
    assert tracks["edge_settling"].any() and tracks[OFF_MAINLINE].any()
    assert tracks["mm"].between(S.MM_DOWNSTREAM - 0.01, S.MM_UPSTREAM + 0.01).all()


@pytest.mark.xfail(
    strict=True,
    reason="run_i24motion appends the off-mainline positions on the 0.1-s grid also at times where the pipeline "
    "output of the same fragment has a row (a ramp vehicle whose positions alternate at the edge of the band)",
)
def test_run_gives_one_row_per_track_and_time(fragments):
    assert not fragments.tracks.duplicated([C.ID, C.TIME]).any()


def test_run_puts_the_main_carriageway_on_lanes_one_to_four_and_the_rest_on_no_lane(fragments):
    tracks = fragments.tracks
    main = tracks[~tracks[OFF_MAINLINE]]
    assert main[C.LANE_FIXED].between(1, 4).mean() > 0.99
    assert (tracks.loc[tracks[OFF_MAINLINE], C.LANE_FIXED] == C.UNASSIGNED_LANE).all()


def test_run_reports_the_window_state_and_the_preparation(window, fragments):
    assert fragments.counts["window_state"] == "free"
    assert fragments.counts["fragments"] == window[C.ID].nunique()
    assert fragments.table.attrs["model"] == "surface"
    assert fragments.links.empty and fragments.low_speed_links.empty


def test_run_without_stitching_keeps_every_fragment_its_own_vehicle(fragments):
    tracks = fragments.tracks
    main = tracks[~tracks[OFF_MAINLINE]]
    assert (main["fragment_id"] == main[C.ID]).all() and not main["is_bridge"].any()


def test_experimental_stitching_gives_fewer_vehicles_than_fragments(fragments, stitched):
    assert stitched.tracks[C.ID].nunique() < fragments.tracks[C.ID].nunique()
    assert len(stitched.links) > 0 and "stage" in stitched.links
    assert stitched.tracks["is_bridge"].any() and stitched.tracks["stitch_joint"].any()
    assert not stitched.low_speed_links["low_speed_link"].any()  # free flow


def test_run_with_an_estimated_table(window):
    options = i24.I24MotionOptions(table="estimate", chunk_minutes=None)
    result = i24.run_i24motion(window, "i24_motion", options=options)
    assert result.counts["window_state"] == "estimated"
    assert result.table.attrs["model"] == "surface"


@pytest.mark.slow
def test_run_in_time_chunks_keeps_every_track_once(window, fragments):
    chunked = i24.run_i24motion(window, "i24_motion", options=i24.I24MotionOptions(chunk_minutes=0.5))
    assert set(chunked.tracks[C.ID]) == set(fragments.tracks[C.ID])
    main = chunked.tracks[~chunked.tracks[OFF_MAINLINE]]
    assert not main.duplicated([C.ID, C.TIME]).any()
    assert len(main) == (~fragments.tracks[OFF_MAINLINE]).sum()


@pytest.mark.parametrize(("option", "value"), [("stitching", "cascade"), ("table", "shipped")])
def test_options_reject_unknown_choices(option, value):
    with pytest.raises(ValueError, match=option):
        i24.I24MotionOptions(**{option: value})


def test_run_refuses_the_experimental_stitching_with_the_pipelines_own(window):
    config = trajlab.load_preset("i24_motion", stitching={"enabled": True})
    with pytest.raises(ValueError, match="stitching.enabled"):
        i24.run_i24motion(window, config, options=i24.I24MotionOptions(stitching="experimental"))
