# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Damped HMM conflict resolution (t_min, t_hold, once per episode); off by default."""

import numpy as np
import pandas as pd

import trajlab
from trajlab.processing.lanes import hmm as H

from tests.processing.lanes.test_lane_hmm_m5 import CENTERS, DETECTOR, _decode, _geometry, _vehicle


def _drift(t0: float, dur: float):
    def lat(t):
        bump = np.clip((t - t0) / 0.3, 0, 1) - np.clip((t - t0 - dur) / 0.3, 0, 1)
        return CENTERS[2] + (3.575 - CENTERS[2]) * bump

    return lat


def _case(dur: float):
    df = pd.concat([_vehicle(1, CENTERS[1], 100.0, noise=0.05, seed=1), _vehicle(2, _drift(10.0, dur), 100.0)],
                   ignore_index=True)  # fmt: skip
    geometry = _geometry()
    out, events, intervals, params = _decode(df, geometry)
    return out, events, intervals, params, geometry


def test_long_conflict_is_resolved_with_and_without_damping():
    out, events, intervals, params, geometry = _case(5.0)
    assert len(H.find_conflicts(out, 1.0)) > 0
    for damping in (None, (1.0, 2.0)):
        res, _, _ = H.resolve_conflicts_hmm(out, intervals, geometry, params, DETECTOR, events, damping=damping)
        assert len(H.find_conflicts(res, 1.0)) == 0
        assert (res.loc[res["id"] == 2, "lane_fixed"] == 2).all()


def test_short_conflict_is_left_alone_by_the_damping():
    out, events, intervals, params, geometry = _case(5.0)
    res0, _, _ = H.resolve_conflicts_hmm(out, intervals, geometry, params, DETECTOR, events)  # feasible labels
    short = res0.copy()
    v2 = short.index[(short["id"] == 2)][300:315]  # vehicle 2 put into lane 1 for 0.5 s (< t_min = 1 s)
    short.loc[v2, "lane_fixed"] = 1
    assert 0 < len(H.find_conflicts(short, 1.0)) * (1 / 30.0) < 1.0
    damped, _, hist = H.resolve_conflicts_hmm(short, intervals, geometry, params, DETECTOR, events, damping=(1.0, 2.0))
    assert (damped["lane_fixed"].to_numpy() == short["lane_fixed"].to_numpy()).all()  # not re-decoded
    assert damped["lane_conflict_unresolved"].any() and hist[0]["penalised_vehicles"] == 0
    frozen, _, hist0 = H.resolve_conflicts_hmm(short, intervals, geometry, params, DETECTOR, events)
    assert hist0[0]["penalised_vehicles"] == 1  # the frozen resolution re-decodes it


def test_hold_window_reaches_t_hold():
    t = pd.date_range("2024-01-01", periods=100, freq="100ms")
    df = pd.DataFrame({"id": 7, "datum": t, "lane_fixed": 2})
    idx = df.index
    local, occupied = np.arange(40, 45), np.full(5, 1)  # 0.5 s episode
    w, lanes = H._hold_window(df, idx, local, occupied, 2.0, pd.DataFrame(), 7)
    assert (t[w[-1]] - t[w[0]]).total_seconds() >= 1.9 and w[0] == 40 and (lanes == 1).all()


def test_damping_on_by_default():
    """Default since 1.0; False restores the frozen conflict resolution."""
    assert trajlab.PipelineConfig().lanes.hmm.conflict_damping is True
    assert (
        trajlab.PipelineConfig.from_dict({"lanes": {"hmm": {"conflict_damping": False}}}).lanes.hmm.conflict_damping
        is False
    )


def test_short_aux_zone_threshold_default_and_off():
    cfg = trajlab.PipelineConfig.from_dict({"lanes": {"hmm": {"min_aux_zone_m": 0.0}}})
    assert cfg.lanes.hmm.min_aux_zone_m == 0.0 and trajlab.PipelineConfig().lanes.hmm.min_aux_zone_m == 50.0


def test_robust_reading_on_by_default():
    p = trajlab.PipelineConfig().perspective
    assert p.view_robust_reading is True and p.view_max_abs_delta_m is None and p.view_robust_margin_pp == 10.0
