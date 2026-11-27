# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""HMM across vehicles (M5): space-time feasibility, duplicate tracks and the EM loop."""

import warnings

import numpy as np
import pandas as pd

from trajlab.processing.lanes import hmm as H
from trajlab.processing.lanes.correction import detect_lane_changes

T0 = pd.Timestamp("2024-01-01 08:00:00")
CENTERS = {1: 2.0, 2: 5.75, 3: 9.5}
DETECTOR = dict(threshold_mps=0.1, median_kernel_sec=0.167, sewma_halfwidth_sec=0.5, sewma_width_sec=0.3164)


def _vehicle(vid, lat, s0, rate_hz=30.0, duration=30.0, speed=25.0, noise=0.0, seed=0) -> pd.DataFrame:
    t = np.arange(0.0, duration, 1.0 / rate_hz)
    lat_v = lat(t) if callable(lat) else np.full(t.shape, float(lat))
    lat_v = lat_v + np.random.default_rng(seed).normal(0.0, noise, t.size)
    return pd.DataFrame(
        {"id": vid, "datum": T0 + pd.to_timedelta(np.round(t * 1e9).astype(np.int64), unit="ns"),
         "pos_lon": s0 + speed * t, "pos_lat": lat_v, "lane": 1, "speed": speed * 3.6, "length": 4.5}
    )  # fmt: skip


def _geometry(offset=0.0, sigma=0.3) -> H.LaneGeometry:
    return H.LaneGeometry(
        s=np.array([0.0, 5000.0]), centers={k: np.array([c + offset] * 2) for k, c in CENTERS.items()},
        sigma={k: sigma for k in CENTERS}, lat_range=(-2.0, 12.0),
    )  # fmt: skip


def _decode(df, geometry, params=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        intervals = detect_lane_changes(df)
    params = params or H.HmmParams()
    out, events = H.assign_lanes_hmm(df, intervals, geometry, params, **DETECTOR)
    return out, events, intervals, params


def test_side_by_side_with_drift_becomes_feasible():
    # Vehicle 2 drives in lane 2 next to vehicle 1 (same s); for 5 s it drifts 0.3 m past the
    # boundary towards lane 1. Decoded independently it would share lane 1 with vehicle 1.
    def drift(t):
        bump = np.clip((t - 10.0) / 2.0, 0, 1) - np.clip((t - 17.0) / 2.0, 0, 1)
        return CENTERS[2] + (3.575 - CENTERS[2]) * bump

    df = pd.concat([_vehicle(1, CENTERS[1], 100.0, noise=0.05, seed=1), _vehicle(2, drift, 100.0)], ignore_index=True)
    geometry = _geometry()
    out, events, intervals, params = _decode(df, geometry)
    assert len(H.find_conflicts(out, 1.0)) > 0  # independent decoding is infeasible
    resolved, _, history = H.resolve_conflicts_hmm(out, intervals, geometry, params, DETECTOR, events)
    assert len(H.find_conflicts(resolved, 1.0)) == 0
    assert (resolved.loc[resolved["id"] == 1, "lane_fixed"] == 1).all()
    assert (resolved.loc[resolved["id"] == 2, "lane_fixed"] == 2).all()
    assert history[0]["conflict_rows"] > 0 and history[-1]["conflict_rows"] == 0
    assert not resolved["lane_conflict_unresolved"].any()


def test_duplicate_track_is_flagged_not_reassigned():
    df = pd.concat(
        [_vehicle(1, CENTERS[2], 100.0, noise=0.02, seed=1), _vehicle(2, CENTERS[2] + 0.1, 100.3, noise=0.02, seed=2)],
        ignore_index=True,
    )
    geometry = _geometry()
    out, events, intervals, params = _decode(df, geometry)
    resolved, _, history = H.resolve_conflicts_hmm(out, intervals, geometry, params, DETECTOR, events)
    assert (resolved["lane_fixed"] == 2).all()
    assert resolved["suspected_duplicate_track"].all()
    assert not resolved["lane_conflict_unresolved"].any()
    assert history[0]["duplicate_pairs"] == 1


def test_em_recovers_offset_centres():
    rng = np.random.default_rng(0)
    frames = []
    vid = 1
    for lane, c in CENTERS.items():
        for j in range(12):
            frames.append(_vehicle(vid, c, s0=rng.uniform(0, 400), noise=0.25, seed=vid, duration=20.0))
            vid += 1
    df = pd.concat(frames, ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        intervals = detect_lane_changes(df)
    start = _geometry(offset=0.5)
    out, _, geometry, history = H.em_lane_assignment(df, intervals, start, H.HmmParams(), DETECTOR, max_iterations=3)
    s_mid = np.linspace(150, 700, 20)
    for lane, c in CENTERS.items():
        err = np.abs(geometry.center_at(lane, s_mid) - c)
        assert np.nanmax(err) < 0.1, (lane, np.nanmax(err))
    assert history[-1]["share_changed"] < 0.001 or len(history) == 4
    truth = np.repeat(list(CENTERS), 12 * len(_vehicle(1, 0.0, 0.0, duration=20.0)))
    assert (out.sort_values(["id", "datum"])["lane_fixed"].to_numpy() == truth).mean() > 0.999
