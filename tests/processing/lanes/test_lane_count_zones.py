# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Lane gain and lane drop (``lanes.lane_count_zones``).

Synthetic straight road, 1000 m, 90 s, 10 Hz, 5 cm noise. Vehicles that leave an ending lane (or
enter a new one) change lanes between the streams of the target lane (no conflicts). Lane numbers of
the pipeline are those of the widest cross-section (lane 1 = rightmost lane present anywhere).
"""

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

import trajlab
from trajlab.analysis.quality import synthetic_battery as sb
from trajlab.io.synthetic import LaneChange, Vehicle, make_scenario
from trajlab.processing.pipeline import LANE_CENTERS_ARTIFACT, PipelineContext, run_steps

V = 30.0  # all vehicles at the same speed: no true in-lane overtakings


def _stream(lane, first_id, spacing, offset, change=None):
    """Vehicles of one lane entering over 90 s; ``change`` = (target lane, x at the start of the change)."""
    out = []
    for k, x0 in enumerate(np.arange(1000.0 - offset, -V * 90.0, -spacing)):
        lc = None
        if change is not None:
            target, x_lc = change
            if x0 < x_lc - 10.0:
                lc = LaneChange(target_lane=target, t_start=(x_lc - x0) / V, duration=4.0)
            else:
                continue  # would start beyond the change point: not in the ending lane
        out.append(Vehicle(id=first_id + k, lane=lane, x0=float(x0), speed=V, lane_change=lc))
    return out


def scenario(kind: str):
    """Returns (scenario, lane-count zones, n_main_lanes, truth -> pipeline lane offset)."""
    if kind == "left_drop":  # lane 3 ends at 600 m
        veh = _stream(1, 1, 60.0, 0.0) + _stream(2, 1000, 60.0, 0.0) + _stream(3, 2000, 120.0, 30.0, change=(2, 430.0))
        zones = [{"lon_start": 560.0, "lon_end": 1100.0, "n_lanes": 2}]
        return veh, zones, 3, 0
    if kind == "left_gain":  # lane 3 starts at 400 m
        veh = _stream(1, 1, 60.0, 0.0) + _stream(2, 1000, 60.0, 0.0) + _stream(2, 2000, 120.0, 30.0, change=(3, 450.0))
        zones = [{"lon_start": 0.0, "lon_end": 450.0, "n_lanes": 2}]
        return veh, zones, 3, 0
    if kind == "right_drop":  # lane 1 ends at 600 m
        veh = _stream(3, 1, 60.0, 0.0) + _stream(2, 1000, 60.0, 0.0) + _stream(1, 2000, 120.0, 30.0, change=(2, 430.0))
        zones = [{"lon_start": 560.0, "lon_end": 1100.0, "n_lanes": 2, "side": "right"}]
        return veh, zones, 3, 0
    if kind == "right_gain":  # an extra lane right of lane 1 on 0-500 m (synthetic lane 0 -> pipeline lane 1)
        veh = _stream(1, 1, 60.0, 0.0) + _stream(2, 1000, 60.0, 0.0) + _stream(0, 2000, 120.0, 30.0, change=(1, 380.0))
        zones = [{"lon_start": 0.0, "lon_end": 500.0, "n_lanes": 3, "side": "right"}]
        return veh, zones, 2, 1
    raise ValueError(kind)


def run(kind: str, gmm_model: str, method: str):
    veh, zones, n_main, shift = scenario(kind)
    sc = make_scenario(veh, 1000.0, 90.0, 10.0, 0.05, 0)
    config = trajlab.PipelineConfig.from_dict({
        "kinematics": {"method": "savgol"}, "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
        "lanes": {"n_main_lanes": n_main, "gmm_model": gmm_model, "lane_count_zones": zones,
                  "assignment_method": "heuristic" if method == "gmm" else method},
        "lane_change": {"enabled": method != "gmm"},
    })  # fmt: skip
    context = PipelineContext(ref_line=sc.ref_line)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        out = run_steps(sc.gdf.copy(), config, context)
    truth = sb.truth_labels(out, sc)["lane_gt"].to_numpy() + shift
    label = out["lane" if method == "gmm" else "lane_fixed"].to_numpy()
    return out, truth, label, context.artifacts[LANE_CENTERS_ARTIFACT]


KINDS = ["left_drop", "left_gain", "right_drop", "right_gain"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("gmm_model", ["free", "restricted"])
def test_step4_labels_with_lane_gain_and_drop(kind, gmm_model):
    out, truth, label, centres = run(kind, gmm_model, "gmm")
    acc = float((label == truth).mean())
    assert acc >= 0.99, (kind, gmm_model, acc)


@pytest.mark.parametrize("kind", ["left_drop", "right_drop"])
def test_no_phantom_lane_after_a_drop(kind):
    """The ending lane has no Step 4 centre more than one window behind the drop (zone starts at 560 m)."""
    _, _, _, centres = run(kind, "restricted", "gmm")
    ending = 3 if kind == "left_drop" else 1
    assert centres[(centres["lane"] == ending)]["km_bin"].max() <= 650.0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", ["heuristic", "hmm"])
def test_step5_with_lane_gain_and_drop(kind, method):
    out, truth, label, _ = run(kind, "restricted", method)
    acc = float((label == truth).mean())
    assert acc >= 0.99, (kind, method, acc)


def test_lane_count_zone_validation():
    with pytest.raises(ValueError):
        trajlab.LaneCountZone(100.0, 50.0, 2)
    with pytest.raises(ValueError):
        trajlab.LaneCountZone(0.0, 50.0, 2, side="middle")
    cfg = trajlab.LanesConfig(n_main_lanes=3, lane_count_zones=[{"lon_start": 0, "lon_end": 10, "n_lanes": 4}])
    assert cfg.max_main_lanes() == 4
    from trajlab.config import lanes_at

    np.testing.assert_array_equal(lanes_at(np.array([5.0, 20.0]), 3, cfg.lane_count_zones), [4, 3])
    assert pd.api.types.is_integer(lanes_at(5.0, 3, cfg.lane_count_zones))


def test_taper_ramp_tolerates_a_late_zone_start(monkeypatch):
    """Right-side drop with the zone placed 90 m behind the physical lane end: a 150 m taper ramp still aligns."""
    import tests.processing.lanes.test_lane_count_zones as module

    original = module.scenario

    def late(kind):
        veh, zones, n_main, shift = original(kind)
        return veh, [{**zones[0], "lon_start": 650.0, "taper_m": 150.0}], n_main, shift

    monkeypatch.setattr(module, "scenario", late)
    out, truth, label, _ = module.run("right_drop", "restricted", "gmm")
    assert (label == truth).mean() >= 0.99


@pytest.mark.parametrize("kind", ["right_drop", "right_gain"])
def test_right_side_changes_need_the_zone(kind, monkeypatch):
    """Without the zone the right road edge moves and every lane is renumbered (documents why zones exist)."""
    import tests.processing.lanes.test_lane_count_zones as module

    original = module.scenario

    def no_zone(k):
        veh, zones, n_main, shift = original(k)
        return veh, [], max(n_main, zones[0]["n_lanes"]), shift

    monkeypatch.setattr(module, "scenario", no_zone)
    out, truth, label, _ = module.run(kind, "restricted", "gmm")
    assert (label == truth).mean() < 0.9
