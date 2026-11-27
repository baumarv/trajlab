# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""HMM lane assignment for single vehicles on synthetic tracks with known truth (M4)."""

import time
import warnings

import numpy as np
import pandas as pd
import pytest

from trajlab.config import AuxLaneZone
from trajlab.processing.lanes import hmm as H
from trajlab.processing.lanes.correction import detect_lane_changes

T0 = pd.Timestamp("2024-01-01 08:00:00")
CENTERS = {1: 2.0, 2: 5.75, 3: 9.5}
BOUNDARY_12 = (CENTERS[1] + CENTERS[2]) / 2


def _geometry(zones=(), sigma=0.3, aux=False) -> H.LaneGeometry:
    centers = {k: np.array([c, c]) for k, c in CENTERS.items()}
    if aux:
        centers[0] = np.array([CENTERS[1] - 3.75] * 2)
    return H.LaneGeometry(
        s=np.array([0.0, 5000.0]), centers=centers, sigma={k: sigma for k in centers}, zones=list(zones),
        lat_range=(-4.0, 12.0),
    )  # fmt: skip


def _track(lat_fn, rate_hz=30.0, duration=40.0, speed=25.0, noise=0.0, seed=0, vid=1) -> pd.DataFrame:
    t = np.arange(0.0, duration, 1.0 / rate_hz)
    lat = lat_fn(t) + np.random.default_rng(seed).normal(0.0, noise, t.size)
    return pd.DataFrame(
        {"id": vid, "datum": T0 + pd.to_timedelta(t, unit="s"), "pos_lon": speed * t, "pos_lat": lat,
         "lane": 1, "speed": speed * 3.6}
    )  # fmt: skip


def _cosine_change(t, t0=15.0, dur=4.0, start=CENTERS[1], end=CENTERS[2]):
    tau = np.clip((t - t0) / dur, 0.0, 1.0)
    return start + (end - start) * (1 - np.cos(np.pi * tau)) / 2


def _run(df, geometry=None, params=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        intervals = detect_lane_changes(df)
    geometry = geometry or _geometry()
    return H.assign_lanes_hmm(df, intervals, geometry, params or H.HmmParams())


def _crossing_index(df, boundary=BOUNDARY_12) -> int:
    lat = df["pos_lat"].to_numpy()
    return int(np.argmax(lat >= boundary))


def test_clean_lane_change_crossing_within_one_sample():
    df = _track(_cosine_change)
    out, events = _run(df)
    change = np.flatnonzero(np.diff(out["lane_fixed"].to_numpy()) != 0) + 1
    assert len(change) == 1 and abs(change[0] - _crossing_index(df)) <= 1
    assert events.iloc[0]["event_type"] == "lane_change"
    assert events.iloc[0]["detected_by"] == "detector+hmm"
    assert (out["lane_confidence"] > 0.5).all()


def test_noise_gives_no_spurious_transitions():
    df = _track(lambda t: np.full(t.shape, CENTERS[2]), noise=0.15, duration=120.0)
    out, events = _run(df)
    assert (out["lane_fixed"] == 2).all()
    assert events.empty or (events["event_type"] != "lane_change").all()


def test_slow_drift_without_detector_event():
    df = _track(lambda t: _cosine_change(t, t0=20.0, dur=60.0), duration=100.0)
    out, events = _run(df)
    lc = events[events["event_type"] == "lane_change"]
    assert len(lc) == 1 and lc.iloc[0]["detected_by"] == "hmm"
    change = np.flatnonzero(np.diff(out["lane_fixed"].to_numpy()) != 0) + 1
    assert abs(change[0] - _crossing_index(df)) <= 1


@pytest.mark.parametrize("amplitude", [2.0, -2.0])
def test_two_metre_excursion_keeps_the_lane(amplitude):
    def lat(t):
        tau = np.clip((t - 15.0) / 4.0, 0.0, 1.0)
        return CENTERS[2] + amplitude * np.sin(np.pi * tau) ** 2

    out, events = _run(_track(lat))
    assert (out["lane_fixed"] == 2).all()
    assert (events["event_type"] == "lateral_excursion").all() and len(events) >= 1
    assert out["is_lateral_excursion"].any() and not out["is_changing_lane"].any()


def test_aborted_lane_change_is_an_excursion():
    def lat(t):  # starts like a 4 s change to the left, turns back at 2.2 m (past the boundary)
        tau = np.clip((t - 15.0) / 3.0, 0.0, 1.0)
        return CENTERS[1] + 2.2 * np.sin(np.pi * tau) ** 2

    out, events = _run(_track(lat))
    assert (out["lane_fixed"] == 1).all()
    assert len(events) >= 1 and (events["event_type"] == "lateral_excursion").all()


def test_merge_from_lane_0_inside_zone():
    zone = AuxLaneZone(lon_start=0.0, lon_end=600.0, kind="acceleration")
    df = _track(lambda t: _cosine_change(t, start=CENTERS[1] - 3.75, end=CENTERS[1]))
    out, events = _run(df, geometry=_geometry(zones=[zone], aux=True))
    lanes = out["lane_fixed"].to_numpy()
    assert lanes[0] == 0 and lanes[-1] == 1
    assert len(np.flatnonzero(np.diff(lanes) != 0)) == 1
    lc = events[events["event_type"] == "lane_change"]
    assert len(lc) == 1 and (lc.iloc[0]["lane_before"], lc.iloc[0]["lane_after"]) == (0, 1)


def test_lane_0_is_invalid_outside_zones():
    df = _track(lambda t: np.full(t.shape, CENTERS[1] - 3.0), duration=10.0)
    out, _ = _run(df, geometry=_geometry(zones=[], aux=True))
    assert (out["lane_fixed"] == 1).all()


@pytest.mark.parametrize("rate_hz", [10.0, 25.0, 30.0])
def test_crossing_is_rate_invariant(rate_hz):
    df = _track(_cosine_change, rate_hz=rate_hz)
    out, _ = _run(df)
    change = np.flatnonzero(np.diff(out["lane_fixed"].to_numpy()) != 0) + 1
    assert len(change) == 1
    t_change = (out["datum"].iloc[change[0]] - T0).total_seconds()
    t_true = (df["datum"].iloc[_crossing_index(df)] - T0).total_seconds()
    assert abs(t_change - t_true) <= 1.0 / rate_hz + 1e-9


def test_deterministic():
    df = pd.concat([_track(_cosine_change, noise=0.1, seed=3), _track(_cosine_change, noise=0.1, seed=4, vid=2)])
    a, ea = _run(df)
    b, eb = _run(df)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ea, eb)


def test_posteriors_are_probabilities():
    df = _track(_cosine_change, noise=0.1)
    out, _ = _run(df)
    assert ((out["lane_confidence"] >= 0) & (out["lane_confidence"] <= 1 + 1e-9)).all()
    assert ((out["lane_posterior_margin"] >= 0) & (out["lane_posterior_margin"] <= 1 + 1e-9)).all()
    # Least certain near the crossing.
    i = _crossing_index(df)
    assert out["lane_confidence"].iloc[i - 3 : i + 3].min() < out["lane_confidence"].iloc[: i - 60].min()


@pytest.mark.slow
def test_runtime_per_1000_vehicle_minutes():
    """Decoding (Viterbi + forward-backward) of 1000 vehicle-minutes at 30 Hz; reported, target < 1 s."""
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 60.0, 1.0 / 30.0)
    tracks = [
        {"t_s": t, "s": 25.0 * t, "d": CENTERS[1 + i % 3] + rng.normal(0, 0.15, t.size),
         "event_dir": np.zeros(t.size, dtype=np.int8)}
        for i in range(1000)
    ]  # fmt: skip
    start = time.perf_counter()
    H.decode_tracks(tracks, _geometry(), H.HmmParams())
    seconds = time.perf_counter() - start
    print(f"HMM decoding: {seconds:.2f} s per 1000 vehicle-minutes at 30 Hz")
    assert seconds < 3.0


def test_pipeline_hmm_on_synthetic_scenario(synthetic):
    """``lanes.assignment_method = "hmm"`` end to end: same output columns plus the confidence columns."""
    import trajlab
    from tests.conftest import run_pipeline_quietly

    config = trajlab.PipelineConfig(lanes=trajlab.LanesConfig(assignment_method="hmm"))
    out = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, config)
    for col in ("lane_fixed", "is_changing_lane", "is_lateral_excursion", "lane_confidence", "lane_posterior_margin"):
        assert col in out.columns
    truth = synthetic.truth["lanes"].set_index(["id", "datum"])["lane"]
    joined = out.set_index(["id", "datum"])["lane_fixed"].to_frame().join(truth, how="inner")
    assert (joined["lane_fixed"] == joined["lane"]).mean() > 0.995
    for vid in (1, 2):
        lanes = out.loc[out["id"] == vid, "lane_fixed"].to_numpy()
        assert (np.diff(lanes) != 0).sum() == 1


def test_aux_lane_exists_in_zones_without_lane0_points():
    """A short zone where Step 4 labelled no point 0 still gets the auxiliary lane as a state (fallback centre)."""
    t = np.arange(0.0, 20.0, 1.0 / 30.0)
    df = pd.DataFrame({"id": 1, "datum": T0 + pd.to_timedelta(t, unit="s"), "pos_lon": 25.0 * t,
                       "pos_lat": CENTERS[1] + 0.05 * np.sin(t), "lane": 1})  # fmt: skip
    df2 = df.assign(id=2, pos_lat=CENTERS[2], lane=2)
    both = pd.concat([df, df2], ignore_index=True)
    zone = AuxLaneZone(lon_start=300.0, lon_end=400.0, kind="deceleration")
    geo = H.geometry_from_labels(both, "lane", np.zeros(len(both), dtype=bool), [zone], min_points=10)
    assert 0 in geo.lanes
    assert geo.center_at(0, np.array([350.0]))[0] == pytest.approx(CENTERS[1] - (CENTERS[2] - CENTERS[1]), abs=0.1)


def test_lane_change_and_return_after_a_few_seconds_is_not_collapsed():
    """Change to lane 2, 5 s there, change back: two lane changes even if the detector intervals are close."""

    def lat(t):
        out_ = _cosine_change(t, t0=10.0, dur=3.0)
        back = _cosine_change(t, t0=13.6, dur=3.0, start=0.0, end=CENTERS[1] - CENTERS[2])
        return out_ + back

    out, events = _run(_track(lat, duration=30.0))
    lanes = out["lane_fixed"].to_numpy()
    assert (np.diff(lanes) != 0).sum() == 2
    assert (events["event_type"] == "lane_change").sum() == 2
