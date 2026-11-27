# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""``run_pipeline`` is the sequence of the entry functions: same result, bit for bit, with ``drone_hgv_paper``.

The entry functions are called by hand with their default parameters, which are those of the preset
``drone_hgv_paper`` (checked field by field against the configuration adapter in the second part).
"""

import dataclasses
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import trajlab
import trajlab.processing._config_adapter as cfg
from trajlab.processing.alignment import AlignmentParams, align_lateral_positions
from trajlab.processing.events import add_event_neighbors
from trajlab.processing.kinematics import KinematicsParams, reconstruct_kinematics
from trajlab.processing.lanes import LaneAssignmentParams, LaneGeometryParams, assign_lanes, estimate_lane_geometry
from trajlab.processing.perspective import PerspectiveParams, correct_perspective
from trajlab.processing.reference_line import project_to_reference_line
from trajlab.processing.stitching import PAPER_STAGES, stitch_fragments
from trajlab.processing.surroundings import compute_surroundings
from trajlab.road_layout import LaneLayout


def _by_hand(raw, ref_line):
    """The pipeline of the preset drone_hgv_paper as a sequence of entry-function calls."""
    tracks = project_to_reference_line(raw, ref_line)  # 01
    tracks = correct_perspective(tracks).tracks  # 02
    tracks = align_lateral_positions(tracks).tracks  # 03
    tracks = stitch_fragments(tracks).tracks  # 04 (no imputation in the preset)
    tracks = reconstruct_kinematics(tracks).tracks  # 05
    geometry = estimate_lane_geometry(tracks)  # 06
    lanes = assign_lanes(geometry.tracks, lane_centers=geometry.centers, road_length_m=ref_line.length)  # 07-09
    tracks = compute_surroundings(lanes.tracks)  # 10 (native rate: no resampling in the preset)
    events = add_event_neighbors(lanes.events, tracks)  # 07, event table
    for col in tracks.columns:  # the pipeline rounds its output to 2 decimals
        if tracks[col].dtype == np.float64:
            tracks[col] = tracks[col].round(2)
    return tracks, events


@pytest.mark.parametrize("direction", [1, -1], ids=["east", "west"])
def test_run_pipeline_equals_the_entry_functions_bit_for_bit(example_raw, example_ref_lines, direction):
    raw = example_raw[example_raw["orientation"] * direction > 0]
    ref_line = example_ref_lines[0 if direction > 0 else 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = trajlab.run_pipeline_detailed(raw, ref_line, trajlab.load_preset("drone_hgv_paper"))
        tracks, events = _by_hand(raw, ref_line)
    pd.testing.assert_frame_equal(pd.DataFrame(tracks), pd.DataFrame(expected.tracks), check_exact=True)
    pd.testing.assert_frame_equal(events, expected.events, check_exact=True)


# ------------------------------------------------------------------ the defaults are those of the preset


@pytest.fixture(scope="module")
def paper():
    return trajlab.load_preset("drone_hgv_paper")


def _fields(obj):
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def test_parameter_defaults_are_the_paper_preset(paper):
    assert cfg.lane_layout(paper) == LaneLayout()
    assert cfg.projection_kwargs(paper) == {"direction_consistency_min": 0.9}
    assert cfg.perspective_kwargs(paper)["params"] == PerspectiveParams()
    assert cfg.alignment_kwargs(paper) == {"params": AlignmentParams(), "layout": LaneLayout(), "lane_width_m": 3.75}
    assert cfg.stitching_kwargs(paper) == {"stages": [dict(s) for s in PAPER_STAGES], "bridge_joints": False,
                                           "bridge_trim_sec": 0.5}  # fmt: skip
    assert _fields(cfg.kinematics_params(paper)) == _fields(KinematicsParams())
    assert cfg.lane_geometry_params(paper) == LaneGeometryParams()
    assert cfg.lane_assignment_params(paper) == LaneAssignmentParams()
    defaults = inspect.signature(compute_surroundings).parameters
    assert cfg.surroundings_kwargs(paper) == {name: defaults[name].default for name in cfg.surroundings_kwargs(paper)}
    assert cfg.event_tolerance_s(paper) is None  # native rate: half the median sampling interval


def test_resampling_is_off_in_the_preset_and_resample_tracks_defaults_to_10_hz(paper):
    from trajlab.processing.surroundings import resample_tracks

    assert paper.resampling.rate_hz is None
    assert inspect.signature(resample_tracks).parameters["rate_hz"].default == 10.0
