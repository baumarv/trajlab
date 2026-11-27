# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Lateral manoeuvre events: lane changes vs. lateral excursions."""

import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import trajlab
from tests.synthetic import T0, frame_times, lane_center

FPS = 30.0


def _background(t: np.ndarray, datum: pd.DatetimeIndex) -> list:
    """Two vehicles that keep lanes 1 and 2 and provide the lane centres."""
    return [
        pd.DataFrame(
            {
                "id": vid,
                "datum": datum,
                "pos_lon": 30.0 * t + 80.0,
                "pos_lat": lane_center(lane),
                "lane": lane,
                "speed": 108.0,
                "length": 4.5,
            }
        )
        for vid, lane in ((10, 1), (20, 2))
    ]


def _vehicle(y: np.ndarray, t: np.ndarray, datum: pd.DatetimeIndex) -> pd.DataFrame:
    """Vehicle 1 following the lateral profile ``y``; its raw lane is the nearest lane centre."""
    centers = np.array([lane_center(1), lane_center(2)])
    lane = np.array([1, 2])[np.argmin(np.abs(y[:, None] - centers[None, :]), axis=1)]
    return pd.DataFrame(
        {"id": 1, "datum": datum, "pos_lon": 25.0 * t, "pos_lat": y, "lane": lane, "speed": 90.0, "length": 4.5}
    )


def _ramp(t: np.ndarray, t_start: float, duration: float, y_from: float, y_to: float) -> np.ndarray:
    tau = np.clip((t - t_start) / duration, 0.0, 1.0)
    return y_from + (y_to - y_from) * (1.0 - np.cos(np.pi * tau)) / 2.0


def _correct(y_fn, total_s: float = 40.0):
    t, datum = frame_times(total_s, FPS)
    df = pd.concat([_vehicle(y_fn(t), t, datum)] + _background(t, datum), ignore_index=True)
    with contextlib.redirect_stdout(io.StringIO()):
        corrected, events, _ = trajlab.apply_lane_correction(df)
    veh = corrected[corrected["id"] == 1].sort_values("datum")
    ev = events[events["id"] == 1].sort_values("time_start") if len(events) else events
    return veh, ev


def test_excursion_within_lane_is_not_a_lane_change():
    """A 2 m move to the left and back inside lane 1 gives two excursions and no lane change."""
    y0 = 1.0  # right part of lane 1 (0 .. 3.75 m); 3.0 m stays inside lane 1
    veh, ev = _correct(lambda t: _ramp(t, 10.0, 4.0, y0, 3.0) + _ramp(t, 20.0, 4.0, 0.0, -2.0))
    assert len(ev) == 2, ev
    assert (ev["event_type"] == "lateral_excursion").all()
    assert (veh["lane_fixed"] == 1).all()
    assert not veh["is_changing_lane"].any()
    assert veh["is_lateral_excursion"].any()
    out = ev.iloc[0]
    assert out["lc_direction"] == 1
    # Largest signed offset from the lane-1 centre (1.875 m) during the outward move: 3.0 - 1.875.
    assert out["max_lateral_offset_m"] == pytest.approx(3.0 - lane_center(1), abs=0.05)


def test_full_lane_change_is_a_lane_change():
    """A complete move from lane 1 to lane 2 is a lane change with the crossover at the boundary."""
    veh, ev = _correct(lambda t: _ramp(t, 18.0, 4.0, lane_center(1), lane_center(2)))
    assert len(ev) == 1
    row = ev.iloc[0]
    assert row["event_type"] == "lane_change"
    assert (row["lane_before"], row["lane_after"]) == (1, 2)
    assert abs((row["time_cross"] - (T0 + pd.Timedelta(seconds=20.0))).total_seconds()) <= 0.1
    assert veh["lane_fixed"].iloc[0] == 1 and veh["lane_fixed"].iloc[-1] == 2
    assert veh["is_changing_lane"].any() and not veh["is_lateral_excursion"].any()
    assert np.isnan(row["max_lateral_offset_m"])


def test_aborted_lane_change_is_an_excursion():
    """A move that crosses the boundary briefly and drifts back slowly is an excursion.

    The outward move (4 s) crosses the lane-1/lane-2 boundary at 3.75 m and
    reaches 4.3 m; the return over 60 s is too slow to be detected, so the
    detected interval crosses the boundary but the lane after it equals the
    lane before it.
    """
    y = lambda t: _ramp(t, 8.0, 4.0, lane_center(1), 4.3) + _ramp(t, 12.0, 60.0, 0.0, lane_center(1) - 4.3)  # noqa: E731
    veh, ev = _correct(y, total_s=80.0)
    assert len(ev) == 1, ev
    row = ev.iloc[0]
    assert row["event_type"] == "lateral_excursion"
    assert row["lane_before"] == row["lane_after"] == 1
    assert (veh["lane_fixed"] == 1).all()
    assert not veh["is_changing_lane"].any()


def test_track_starting_inside_a_lane_change_is_a_lane_change():
    """A vehicle first observed during its lane change: the lane before is the lane of its first position."""
    t, datum = frame_times(40.0, FPS)
    y = _ramp(t, 10.0, 4.0, lane_center(2), lane_center(1))
    vehicle = _vehicle(y, t, datum)
    vehicle = vehicle[t >= 11.0]  # enters the recorded area 1 s into the manoeuvre
    df = pd.concat([vehicle] + _background(t, datum), ignore_index=True)
    with contextlib.redirect_stdout(io.StringIO()):
        corrected, events, _ = trajlab.apply_lane_correction(df)
    ev = events[events["id"] == 1]
    assert len(ev) == 1
    assert ev.iloc[0]["event_type"] == "lane_change"
    assert (ev.iloc[0]["lane_before"], ev.iloc[0]["lane_after"]) == (2, 1)


# =============================================================================
# Task 2: one event table from Step 5, enriched after Step 6
# =============================================================================
def _run_with_events(gdf, ref_line, config=None):
    with contextlib.redirect_stdout(io.StringIO()):
        result = trajlab.run_pipeline_detailed(gdf, ref_line=ref_line, config=config)
    return result.tracks, result.events


def test_run_pipeline_returns_only_the_tracks(synthetic, synthetic_out):
    """``run_pipeline`` returns only the processed DataFrame; the events come with ``run_pipeline_detailed``."""
    assert isinstance(synthetic_out, pd.DataFrame)


def test_events_from_pipeline_match_truth(synthetic):
    """Pipeline events: crossover within 0.1 s of the truth, correct neighbours at start and end."""
    from tests.synthetic import _true_neighbours

    out, events = _run_with_events(synthetic.gdf, synthetic.ref_line)
    assert isinstance(out, pd.DataFrame)
    truth_lanes = synthetic.truth["lanes"]
    for _, cross in synthetic.truth["crossovers"].iterrows():
        ev = events[(events["id"] == cross["id"]) & (events["event_type"] == "lane_change")]
        assert len(ev) == 1, ev
        ev = ev.iloc[0]
        assert abs((ev["time_cross"] - cross["datum_cross"]).total_seconds()) <= 0.1

        side = "left" if cross["direction"] == "left" else "right"
        t_start = (ev["time_start"] - T0).total_seconds()
        t_end = (ev["time_end"] - T0).total_seconds()
        nb_start = _true_neighbours(truth_lanes, [t_start], FPS).set_index("id").loc[cross["id"]]
        nb_end = _true_neighbours(truth_lanes, [t_end], FPS).set_index("id").loc[cross["id"]]
        for col_event, col_truth, truth_row in (
            ("id_front_start", f"id_front_{side}", nb_start),
            ("id_rear_start", f"id_rear_{side}", nb_start),
            ("id_front_end", "id_front", nb_end),
            ("id_rear_end", "id_rear", nb_end),
        ):
            got, want = ev[col_event], truth_row[col_truth]
            assert (pd.isna(got) and pd.isna(want)) or got == want, (cross["id"], col_event, got, want)
        assert not pd.isna(ev["id_front_lc"]) or not pd.isna(ev["id_rear_lc"])


@pytest.mark.parametrize("method", ["heuristic", "hmm"])
def test_lane_change_events_match_lane_transitions(example_raw, example_ref_lines, method):
    """Each vehicle has as many lane_change events as lane transitions in lane_fixed.

    The only allowed exception are vehicles whose lane_fixed was changed by
    the conflict heuristic (lane_conflict_resolved): it can add a transition
    of its own (e.g. rows moved to the neighbouring lane during a lane change);
    such vehicles stay rare.
    """
    for sign, ref in ((1, example_ref_lines[0]), (-1, example_ref_lines[1])):
        config = trajlab.PipelineConfig.from_dict({"lanes": {"assignment_method": method}})
        out, events = _run_with_events(example_raw[example_raw["orientation"] * sign > 0], ref, config)
        ordered = out.sort_values(["id", "datum"])
        transitions = ordered.groupby("id")["lane_fixed"].apply(lambda s: int((s.diff().fillna(0) != 0).sum()))
        lc_counts = events[events["event_type"] == "lane_change"].groupby("id").size()
        lc_counts = lc_counts.reindex(transitions.index, fill_value=0)
        mismatch = transitions[transitions != lc_counts].index
        flag = "lane_conflict_resolved" if "lane_conflict_resolved" in ordered else "lane_conflict_unresolved"
        heuristic = ordered.groupby("id")[flag].any()
        unexplained = [vid for vid in mismatch if not heuristic[vid]]
        assert not unexplained, pd.DataFrame({"transitions": transitions, "events": lc_counts}).loc[unexplained]
        assert len(mismatch) <= 0.1 * len(transitions)


def test_near_road_end_flag():
    """Events whose crossing lies within ``edge_buffer_m`` of either end are flagged."""
    from trajlab.processing.pipeline import flag_near_road_end

    datum = pd.date_range(T0, periods=101, freq="100ms")
    df = pd.DataFrame({"id": 1, "datum": datum, "pos_lon": np.linspace(0.0, 500.0, 101)})
    events = pd.DataFrame(
        {
            "id": [1, 1, 1],
            "event_type": ["lane_change", "lane_change", "lateral_excursion"],
            "time_cross": [datum[2], datum[50], pd.NaT],  # 10 m, 250 m, -
            "time_lc": [datum[2], datum[50], datum[98]],  # excursion peak at 490 m
        }
    )
    out = flag_near_road_end(events, df, buffer_m=30.0, road_length_m=500.0)
    assert out["near_road_end"].tolist() == [True, False, True]
    assert trajlab.PipelineConfig().lane_change.edge_buffer_m == 30.0
