# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Stitching options on tiny synthetic fragments: overlap gate, ambiguity margin, link table, bridges."""

import numpy as np
import pandas as pd

from trajlab.processing.stitching.cascade import (
    StitchingStage,
    bridge_joints,
    cascaded_stitching,
    stitch_trajectories,
)

T0 = pd.Timestamp("2024-01-01")


def _frag(fid, t0, t1, x0, y, v=20.0, length=4.5, dt=0.1):
    t = np.round(np.arange(t0, t1 + dt / 2, dt), 2)
    return pd.DataFrame(
        {
            "id": fid,
            "datum": T0 + pd.to_timedelta(t, unit="s"),
            "pos_lon": x0 + v * (t - t0),
            "pos_lat": float(y),
            "length": length,
            "class": "Car",
        }
    )


def _two_cameras(dx=1.0, dy=0.1):
    """Tail 0-10 s and a head from the next camera that starts 1.5 s before the tail ends, offset by (dx, dy)."""
    tail = _frag(1, 0.0, 10.0, 0.0, 10.0)
    head = _frag(2, 8.5, 20.0, 170.0 + dx, 10.0 + dy)
    return pd.concat([tail, head], ignore_index=True)


def test_overlap_is_linked_only_with_the_option():
    df = _two_cameras()
    plain = stitch_trajectories(df, StitchingStage(max_gap_sec=3.0))
    assert plain["id"].nunique() == 2  # the original method needs 0 < dt
    links = []
    st = stitch_trajectories(df, StitchingStage(max_gap_sec=3.0, max_overlap_sec=3.0), links_out=links)
    assert st["id"].nunique() == 1
    assert len(links) == 1 and links[0]["linked"] and links[0]["dt"] < 0
    assert abs(links[0]["dx"] - 1.0) < 0.05 and abs(links[0]["dy"] - 0.1) < 0.05


def test_overlap_gate_rejects_a_laterally_distant_head():
    df = _two_cameras(dy=2.5)  # another lane
    st = stitch_trajectories(df, StitchingStage(max_gap_sec=3.0, max_overlap_sec=3.0, overlap_max_dy_m=1.5))
    assert st["id"].nunique() == 2
    df = _two_cameras(dx=12.0)  # 12 m apart at the same time: another vehicle
    st = stitch_trajectories(df, StitchingStage(max_gap_sec=3.0, max_overlap_sec=3.0, overlap_max_dx_m=10.0))
    assert st["id"].nunique() == 2


def test_contained_head_is_a_duplicate_not_a_continuation():
    tail = _frag(1, 0.0, 10.0, 0.0, 10.0)
    dup = _frag(2, 4.0, 9.0, 80.0, 10.0)  # ends before the tail: parallel track
    st = stitch_trajectories(pd.concat([tail, dup]), StitchingStage(max_gap_sec=3.0, max_overlap_sec=6.0))
    assert st["id"].nunique() == 2


def test_ambiguity_margin_leaves_close_alternatives_unlinked_and_reports_them():
    tail = _frag(1, 0.0, 10.0, 0.0, 10.0)
    h1 = _frag(2, 10.5, 20.0, 210.0, 10.0)
    h2 = _frag(3, 10.5, 20.0, 210.4, 10.05)  # almost the same prediction error
    df = pd.concat([tail, h1, h2], ignore_index=True)
    links = []
    st = stitch_trajectories(df, StitchingStage(max_gap_sec=3.0, ambiguity_margin=2.0), links_out=links)
    assert st["id"].nunique() == 3
    assert len(links) == 1 and links[0]["ambiguous"] and not links[0]["linked"] and links[0]["n_alternatives"] >= 1
    st = stitch_trajectories(df, StitchingStage(max_gap_sec=3.0), links_out=[])  # without the margin: best pair
    assert st["id"].nunique() == 2


def test_links_out_records_stage_and_confidence_in_the_cascade():
    df = pd.concat([_two_cameras(), _frag(3, 21.0, 30.0, 421.0, 10.0)], ignore_index=True)
    stages = [{"max_gap_sec": 1e-6, "max_overlap_sec": 3.0}, {"max_gap_sec": 2.0}]
    links = []
    st = cascaded_stitching(df, stages=stages, links_out=links, keep_fragment_id=True)
    assert st["id"].nunique() == 1 and "fragment_id" in st
    assert sorted(rec["stage"] for rec in links if rec["linked"]) == [0, 1]
    assert all(0.0 <= rec["confidence"] <= 1.0 for rec in links)


def test_bridge_joints_removes_the_overlap_and_is_continuous():
    st = cascaded_stitching(
        _two_cameras(dx=1.0), stages=[{"max_gap_sec": 1e-6, "max_overlap_sec": 3.0}], keep_fragment_id=True
    )
    br = bridge_joints(st)
    t = (br["datum"] - br["datum"].min()).dt.total_seconds().to_numpy()
    assert np.all(np.diff(t) > 0)  # no interleaved samples of two cameras
    assert br["is_bridge"].any() and br["stitch_joint"].sum() == 1
    v = np.diff(br["pos_lon"].to_numpy()) / np.diff(t)
    assert np.abs(v - 20.0).max() < 2.0  # the 1-m camera offset is spread, not a step
