# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Event-level data-quality gate on small synthetic scenes at 10 Hz with known results."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
import yaml

from trajlab import conventions as C
from trajlab.analysis.quality import gate

T0 = pd.Timestamp("2024-01-01 08:00:00", tz="UTC")
#: Lane width of the synthetic road [m].
LANE_W = 3.5
#: Observed range of the synthetic road [m].
VIEW = (0.0, 1000.0)
#: Lateral start and line crossing of the subject's lane change [s after T0].
T_START, T_CROSS = 15.0, 18.0
SUBJECT, LEAD, LAG, LATECOMER = 1, 2, 3, 4


def _vehicle(
    vid: int, *, s0: float, lane: int, t_from: float = 0.0, t_to: float = 40.0, front: float = np.nan
) -> pd.DataFrame:
    """One vehicle at 10 Hz and 10 m/s in the centre of ``lane``; ``pos_lon`` is ``s0`` at T0."""
    k = np.arange(round(t_from * 10), round(t_to * 10) + 1)
    t = k / 10.0
    return pd.DataFrame(
        {
            C.ID: vid,
            C.TIME: T0 + pd.to_timedelta(k * 100, unit="ms"),
            C.POS_LON: s0 + 10.0 * t,
            C.POS_LAT: (lane - 0.5) * LANE_W,
            C.LANE_FIXED: lane,
            C.LANE_CONFIDENCE: 1.0,
            C.ACCELERATION: 0.0,
            C.ID_FRONT: front,
            C.LENGTH: 4.5,
            "is_bridge": False,
        }
    )


def _seconds(tracks: pd.DataFrame) -> pd.Series:
    """Time of every row [s after T0]."""
    return (tracks[C.TIME] - T0).dt.total_seconds()


def _scene(*, subject_from: float = 0.0) -> pd.DataFrame:
    """Subject 1 changes from lane 1 to 2 (lateral 15-21 s, crossing 18 s) between lead 2 and lag 3 in lane 2.

    The subject is at 450 m at its lateral start; the lead is 40 m ahead, the lag 30 m behind and follows the lead.
    """
    subject = _vehicle(SUBJECT, s0=300.0, lane=1, t_from=subject_from)
    t = _seconds(subject)
    progress = ((t - T_START) / 6.0).clip(0.0, 1.0)
    subject[C.POS_LAT] = 0.5 * LANE_W + progress * LANE_W
    subject[C.LANE_FIXED] = np.where(t >= T_CROSS, 2, 1)
    lead = _vehicle(LEAD, s0=340.0, lane=2)
    lag = _vehicle(LAG, s0=270.0, lane=2, front=LEAD)
    return pd.concat([subject, lead, lag], ignore_index=True)


def _events(*, lead: float = LEAD, lag: float = LAG) -> pd.DataFrame:
    """The subject's lane change 1 -> 2 as selected by ``detect_gate_events``."""
    raw = pd.DataFrame(
        {
            C.ID: [SUBJECT],
            "time_start": [T0 + pd.Timedelta(seconds=T_START)],
            "time_cross": [T0 + pd.Timedelta(seconds=T_CROSS)],
            "lane_before": [1],
            "lane_after": [2],
            "id_front_lc": [lead],
            "id_rear_lc": [lag],
        }
    )
    return gate.detect_gate_events(raw)


def _set_at(tracks: pd.DataFrame, vid: int, column: str, value: object, t_from: float, t_to: float) -> pd.DataFrame:
    """Copy of ``tracks`` with ``column`` of vehicle ``vid`` set to ``value`` for ``t_from <= t < t_to`` [s]."""
    out = tracks.copy()
    t = _seconds(out)
    out.loc[(out[C.ID] == vid) & (t >= t_from) & (t < t_to), column] = value
    return out


@pytest.fixture(scope="module")
def thresholds() -> gate.GateThresholds:
    """The shipped thresholds."""
    return gate.read_gate_thresholds()


def _reason(tracks: pd.DataFrame, events: pd.DataFrame, th: gate.GateThresholds, **kw) -> str:
    """Reason of the single event of a lane-change gate (``analysis`` and ``view`` overridable)."""
    kw.setdefault("analysis", "lane_change")
    kw.setdefault("view", VIEW)
    out = gate.evaluate_gate(tracks, events, kw.pop("analysis"), thresholds=th, **kw)
    assert len(out) == 1
    return out["reason"].iloc[0]


# --- read_gate_thresholds ---------------------------------------------------------------------------------------


def test_shipped_thresholds_have_documented_values(thresholds):
    assert thresholds.max_gap_s == 0.25
    assert thresholds.max_bridged_share == 0.2
    assert thresholds.view_edge_m == 50.0
    assert thresholds.ramp_edge_m == 100.0
    assert thresholds.phantom_range_m == 50.0
    assert thresholds.absent_range_m == 100.0
    assert thresholds.min_confidence == 0.9
    assert thresholds.min_confident_share == 0.96
    assert thresholds.max_abs_acc == pytest.approx(3.33061)
    assert thresholds.max_abs_jerk == pytest.approx(3.925)
    assert thresholds.max_lateral_sweep_m == pytest.approx(9.29244)


def test_every_threshold_has_a_source_and_a_reason():
    data = yaml.safe_load(gate._THRESHOLDS_FILE.read_text(encoding="utf-8"))
    for name in (f.name for f in dataclasses.fields(gate.GateThresholds)):
        assert data[name]["source"] in ("reference", "set"), name
        assert str(data[name]["reason"]).strip(), name


def test_custom_threshold_file_is_read(tmp_path):
    data = yaml.safe_load(gate._THRESHOLDS_FILE.read_text(encoding="utf-8"))
    data["max_abs_acc"]["value"] = 7.5
    path = tmp_path / "gate.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    th = gate.read_gate_thresholds(path)
    assert th.max_abs_acc == 7.5 and th.max_gap_s == 0.25


# --- detect_gate_events -----------------------------------------------------------------------------------------


def test_merges_and_main_lane_changes_are_kept_with_their_kind():
    t = [T0 + pd.Timedelta(seconds=s) for s in range(6)]
    raw = pd.DataFrame(
        {
            C.ID: [1, 2, 3, 4, 5, 6],
            "time_start": t,
            "time_cross": [t[0], t[1], t[2], pd.NaT, t[4], t[5]],
            "lane_before": [0, 2, 1, 1, 1, 1],
            "lane_after": [1, 3, 0, 2, 2, 1],
            C.NEAR_ROAD_END: [False, False, False, False, True, False],
        }
    )
    out = gate.detect_gate_events(raw)
    assert out[C.ID].tolist() == [1, 2]
    assert out["kind"].tolist() == ["merge", "lane_change"]
    assert pd.api.types.is_datetime64_any_dtype(out["t_start"]) and out["t_cross"].iloc[1] == t[1]


# --- track_ends -------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ends_scene() -> pd.DataFrame:
    """Tracks beginning and ending at the time edges, the view edges, a ramp zone edge and in the middle.

    Background 1 spans the data (0-40 s); 2 begins at the view edge; 3 begins mid view on lane 2; 4 begins on
    lane 1 at the start of the on-ramp zone (300, 600); 5 does so on lane 2; 6 ends at the far view edge; 7 ends mid
    view; 8 ends on lane 1 at the end of the off-ramp zone (100, 650).
    """
    return pd.concat(
        [
            _vehicle(1, s0=100.0, lane=1),
            _vehicle(2, s0=-80.0, lane=1, t_from=10.0),  # first at 20 m
            _vehicle(3, s0=400.0, lane=2, t_from=10.0),  # first at 500 m
            _vehicle(4, s0=210.0, lane=1, t_from=10.0),  # first at 310 m
            _vehicle(5, s0=210.0, lane=2, t_from=10.0),
            _vehicle(6, s0=780.0, lane=1, t_to=20.0),  # last at 980 m
            _vehicle(7, s0=300.0, lane=1, t_to=20.0),  # last at 500 m
            _vehicle(8, s0=460.0, lane=1, t_to=20.0),  # last at 660 m
        ],
        ignore_index=True,
    )


def _legitimate(ends: pd.DataFrame, end: str) -> dict[int, bool]:
    """``legitimate`` per vehicle for one ``end`` (``"first"`` / ``"last"``)."""
    rows = ends[ends["end"] == end]
    return dict(zip(rows[C.ID], rows["legitimate"]))


def test_track_ends_at_view_time_and_ramp_edges_are_legitimate(ends_scene, thresholds):
    ends = gate.track_ends(ends_scene, VIEW, entry_zones=[(300.0, 600.0)], exit_zones=[(100.0, 650.0)],
                           thresholds=thresholds)  # fmt: skip
    first, last = _legitimate(ends, "first"), _legitimate(ends, "last")
    assert first == {1: True, 2: True, 3: False, 4: True, 5: False, 6: True, 7: True, 8: True}
    assert last == {1: True, 2: True, 3: True, 4: True, 5: True, 6: True, 7: False, 8: True}
    assert set(ends.columns) >= {C.ID, C.TIME, C.POS_LON, "lane", "end", "legitimate"}


def test_ramp_max_lane_widens_the_ramp_rule(ends_scene, thresholds):
    ends = gate.track_ends(ends_scene, VIEW, entry_zones=[(300.0, 600.0)], ramp_max_lane=2, thresholds=thresholds)
    assert _legitimate(ends, "first")[5]
    assert not _legitimate(ends, "first")[3]  # 190 m from the zone start


def test_track_end_without_zones_is_not_a_ramp_end(ends_scene, thresholds):
    ends = gate.track_ends(ends_scene, VIEW, thresholds=thresholds)
    assert not _legitimate(ends, "first")[4] and not _legitimate(ends, "last")[8]


# --- spawn_vanish_rates -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vanish_scene() -> pd.DataFrame:
    """Vehicle 1 travels 400 m (100-500 m) over 0-40 s; vehicle 2 travels 200 m and vanishes at 400 m at 20 s."""
    tracks = pd.concat([_vehicle(1, s0=100.0, lane=1), _vehicle(2, s0=200.0, lane=2, t_to=20.0)], ignore_index=True)
    return tracks.assign(off_mainline=False)


def test_one_track_ending_mid_view_gives_one_vanish_per_vehicle_km(vanish_scene, thresholds):
    rates = gate.spawn_vanish_rates(vanish_scene, VIEW, thresholds=thresholds)
    assert rates["vkm"] == pytest.approx(0.6)
    assert rates["vanish_per_vkm"] == pytest.approx(1 / 0.6)
    assert rates["spawn_per_vkm"] == 0.0
    assert "vkm_away_from_breaks" not in rates


def test_end_at_a_camera_break_is_excluded_from_the_away_rate(vanish_scene, thresholds):
    rates = gate.spawn_vanish_rates(vanish_scene, VIEW, breaks=np.array([410.0]), thresholds=thresholds)
    assert rates["vanish_per_vkm"] == pytest.approx(1 / 0.6)
    assert rates["vanish_per_vkm_away_from_breaks"] == 0.0
    # travel from 350 m to 470 m lies at the break: 1 m per sample of 1 and 2 outside it
    assert rates["vkm_away_from_breaks"] == pytest.approx((250 + 29 + 150) / 1000.0)


def test_off_mainline_rows_are_ignored(vanish_scene, thresholds):
    ramp = _vehicle(3, s0=300.0, lane=1, t_to=20.0).assign(off_mainline=True)
    with_ramp = pd.concat([vanish_scene, ramp], ignore_index=True)
    assert gate.spawn_vanish_rates(with_ramp, VIEW, thresholds=thresholds) == pytest.approx(
        gate.spawn_vanish_rates(vanish_scene, VIEW, thresholds=thresholds)
    )


# --- evaluate_gate ----------------------------------------------------------------------------------------------


def test_clean_lane_change_with_lead_and_lag_passes(thresholds):
    out = gate.evaluate_gate(_scene(), _events(), "lane_change", view=VIEW, thresholds=thresholds)
    row = out.iloc[0]
    assert row["reason"] == "ok" and bool(row["passes"])
    assert (row["subject_status"], row["lead_status"], row["lag_status"]) == ("ok", "ok", "ok")
    assert row["event"] == f"{SUBJECT}@{(T0 + pd.Timedelta(seconds=T_START)).value / 1e9:.1f}"
    assert row["subject_lateral_sweep_m"] == pytest.approx(LANE_W, abs=0.1) and row["phantoms"] == 0


def test_window_ends_before_the_sample_at_its_end(thresholds):
    out = gate.evaluate_gate(_scene(), _events(), "lane_change", view=VIEW, thresholds=thresholds)
    assert out["subject_lateral_sweep_m"].iloc[0] < LANE_W  # the last sample, at t1 = 21 s, is outside [t0, t1)


def test_lane_change_is_not_judged_by_the_merge_analysis(thresholds):
    out = gate.evaluate_gate(_scene(), _events(), "gap_acceptance_onramp", view=VIEW, thresholds=thresholds)
    assert out.empty


def test_follower_reaction_of_a_clean_change_passes(thresholds):
    out = gate.evaluate_gate(_scene(), _events(), "follower_reaction", view=VIEW, thresholds=thresholds)
    assert out["reason"].iloc[0] == "ok" and out["lag_leader_status"].iloc[0] == "ok"


def test_subject_track_starting_mid_view_inside_the_window_fails(thresholds):
    assert _reason(_scene(subject_from=12.0), _events(), thresholds) == "subject:track_end"


def test_subject_track_starting_at_the_view_edge_is_censored(thresholds):
    # first position 420 m, within view_edge_m of the view start 400 m
    assert _reason(_scene(subject_from=12.0), _events(), thresholds, view=(400.0, 1000.0)) == "censored"


def test_missing_lead_with_the_road_ahead_in_view_is_absent_and_passes(thresholds):
    out = gate.evaluate_gate(_scene(), _events(lead=np.nan), "lane_change", view=VIEW, thresholds=thresholds)
    assert out["lead_status"].iloc[0] == "absent"
    assert out["reason"].iloc[0] == "ok" and bool(out["passes"].iloc[0])


def test_missing_lead_with_the_road_ahead_out_of_view_is_censored(thresholds):
    # subject at 450 m at its lateral start: 550 m is beyond the view end
    out = gate.evaluate_gate(_scene(), _events(lead=np.nan), "lane_change", view=(0.0, 500.0), thresholds=thresholds)
    assert out["lead_status"].iloc[0] == "not_observed" and out["reason"].iloc[0] == "censored"


def test_follower_reaction_without_a_lag_is_not_applicable(thresholds):
    assert _reason(_scene(), _events(lag=np.nan), thresholds, analysis="follower_reaction") == "not_applicable"


def test_vehicle_appearing_near_the_subject_in_the_target_lane_is_a_phantom(thresholds):
    # appears at 16 s at 480 m in lane 2; the subject is at 460 m
    tracks = pd.concat([_scene(), _vehicle(LATECOMER, s0=320.0, lane=2, t_from=16.0)], ignore_index=True)
    assert _reason(tracks, _events(), thresholds) == "scene:phantom"


def test_vehicle_appearing_far_from_the_subject_is_no_phantom(thresholds):
    tracks = pd.concat([_scene(), _vehicle(LATECOMER, s0=440.0, lane=2, t_from=16.0)], ignore_index=True)  # 600 m
    assert _reason(tracks, _events(), thresholds) == "ok"


@pytest.mark.parametrize("role, vid", [("subject", SUBJECT), ("lead", LEAD), ("lag", LAG)])
def test_acceleration_spike_fails_plausible_for_its_role(thresholds, role, vid):
    tracks = _set_at(_scene(), vid, C.ACCELERATION, 5.0, 16.0, 16.1)
    assert _reason(tracks, _events(), thresholds) == f"{role}:plausible"


def test_low_lane_confidence_fails_lane_confident(thresholds):
    tracks = _set_at(_scene(), SUBJECT, C.LANE_CONFIDENCE, 0.5, 0.0, 41.0)
    assert _reason(tracks, _events(), thresholds) == "subject:lane_confident"


def test_bridged_share_above_the_limit_fails_observed(thresholds):
    tracks = _set_at(_scene(), SUBJECT, "is_bridge", True, 12.0, 16.0)  # 40 of 111 samples of the window
    assert _reason(tracks, _events(), thresholds) == "subject:observed"


def test_phantom_takes_precedence_over_a_kinematic_failure(thresholds):
    tracks = pd.concat([_scene(), _vehicle(LATECOMER, s0=320.0, lane=2, t_from=16.0)], ignore_index=True)
    tracks = _set_at(tracks, SUBJECT, C.ACCELERATION, 5.0, 16.0, 16.1)
    assert _reason(tracks, _events(), thresholds) == "scene:phantom"


def test_unknown_analysis_raises_key_error(thresholds):
    with pytest.raises(KeyError, match="analysis must be one of"):
        gate.evaluate_gate(_scene(), _events(), "overtaking", view=VIEW, thresholds=thresholds)


def test_open_thresholds_let_a_kinematic_failure_pass(thresholds):
    open_th = dataclasses.replace(
        thresholds, max_abs_acc=np.inf, max_abs_jerk=np.inf, min_confident_share=0.0, max_lateral_sweep_m=np.inf
    )
    tracks = _set_at(_scene(), SUBJECT, C.ACCELERATION, 5.0, 16.0, 16.1)
    out = gate.evaluate_gate(tracks, _events(), "lane_change", view=VIEW, thresholds=open_th)
    assert out["reason"].iloc[0] == "ok"
    assert out["subject_max_abs_acc"].iloc[0] == 5.0
