# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Leader changes as in ANT 2027, and their split by fragment boundaries on fragmented data."""

import numpy as np
import pandas as pd

from trajlab.analysis.quality.lane_metrics import detect_leader_changes, label_transitions, leader_change_counts

T0 = pd.Timestamp("2022-11-22 07:30:00")


def _vehicle(vid, lon0, t_from, t_to, lane=1, speed_kmh=72.0):
    t = np.arange(t_from, t_to, 0.1)
    return pd.DataFrame({"id": vid, "datum": T0 + pd.to_timedelta(t, unit="s"), "pos_lon": lon0 + 20.0 * t,
                         "speed": speed_kmh, "length": 4.5, "lane_fixed": lane})  # fmt: skip


def _changes(tracks, lane_changes=None):
    tracks = tracks.sort_values(["id", "datum"]).reset_index(drop=True)
    if lane_changes is None:
        lane_changes = pd.DataFrame(columns=["id", "time_start", "time_end"])
    return detect_leader_changes(tracks, lane_changes, label_changes=label_transitions(tracks))


def test_the_end_of_the_old_leaders_fragment_explains_the_change():
    # ego 1 follows 2; 2's fragment ends at 10 s, then 3 (further ahead) is the leader
    tracks = pd.concat([_vehicle(1, 0.0, 0, 20), _vehicle(2, 30.0, 0, 10), _vehicle(3, 80.0, 0, 20)])
    changes = _changes(tracks)
    assert changes[["id", "id_front_before", "id_front"]].values.tolist() == [[1, 2, 3]]
    assert changes["reason"].tolist() == ["exit"] and changes["split"].tolist() == ["old_leader_end"]


def test_a_new_fragment_ahead_is_unexplained_by_the_ant_definition_and_split_off():
    # ego 1 follows 3; at 10 s a fragment 2 starts between them (the continuation of a vehicle after a hand-over)
    tracks = pd.concat([_vehicle(1, 0.0, 0, 20), _vehicle(3, 80.0, 0, 20), _vehicle(2, 40.0, 10, 20)])
    changes = _changes(tracks)
    assert changes["reason"].tolist() == ["unexplained"] and not changes["explained"].any()
    assert changes["split"].tolist() == ["new_leader_start"]
    counts = leader_change_counts(changes)
    assert counts["unexplained_ant"] == 1 and counts["new_leader_start"] == 1 and counts["unexplained"] == 0


def test_a_change_without_lane_change_or_fragment_boundary_stays_unexplained():
    # 2 changes its label from lane 2 to lane 1 at 10 s without a detected lane change (a re-assignment)
    two = _vehicle(2, 30.0, 0, 20, lane=2)
    two.loc[two["datum"] >= T0 + pd.Timedelta(seconds=10), "lane_fixed"] = 1
    tracks = pd.concat([_vehicle(1, 0.0, 0, 20), two, _vehicle(3, 80.0, 0, 20)])
    changes = _changes(tracks)
    assert changes["split"].tolist() == ["unexplained"]
    assert changes["explained_old"].tolist() == [True]  # the earlier definition: any label change explains


def test_a_detected_lane_change_of_the_new_leader_explains_the_change():
    two = _vehicle(2, 30.0, 0, 20, lane=2)
    two.loc[two["datum"] >= T0 + pd.Timedelta(seconds=10), "lane_fixed"] = 1
    tracks = pd.concat([_vehicle(1, 0.0, 0, 20), two, _vehicle(3, 80.0, 0, 20)])
    cut_in = pd.DataFrame({"id": [2], "time_start": [T0 + pd.Timedelta(seconds=8)],
                           "time_end": [T0 + pd.Timedelta(seconds=11)]})  # fmt: skip
    changes = _changes(tracks, cut_in)
    assert changes["reason"].tolist() == ["new"] and changes["split"].tolist() == ["lane_change"]
