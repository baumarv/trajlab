# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Lane tracks, site classification, lane assignment and provider-label checks on synthetic layouts (§3.2)."""

import numpy as np
import pandas as pd

from trajlab.processing.lanes import geometric as LG


def _layout(lanes, s_max=600.0, ds=5.0):
    """Synthetic layout: ``lanes`` = list of (d_centre(s) callable, type(s) callable, width(s) callable, s0, s1)."""
    rows = []
    for i, (dc, ty, w, s0, s1) in enumerate(lanes):
        for s in np.arange(s0, s1, ds):
            wi = w(s)
            rows.append({"road": "r", "section": 0, "lane": i, "side": -1, "type": ty(s), "width": wi, "s_ref": s, "d_centre": dc(s),  # noqa: E501
                         "d_inner": dc(s) + wi / 2, "d_outer": dc(s) - wi / 2})  # fmt: skip
    return pd.DataFrame(rows)


def _const(v):
    return lambda s: v


MAIN = [(_const(0.0), _const("driving"), _const(3.75), 0, 600), (_const(-3.75), _const("driving"), _const(3.75), 0, 600),  # noqa: E501
        (_const(-7.5), _const("driving"), _const(3.75), 0, 600)]  # fmt: skip


def test_acceleration_lane_drop_is_classified():
    ramp = (
        lambda s: -11.25 - max(0.0, (150 - s) / 10),
        _const("onRamp"),
        lambda s: 3.75 if s < 400 else max(3.75 - (s - 400) / 40, 0.0),
        50,
        550,
    )
    tr = LG.lane_tracks(_layout(MAIN + [ramp]))
    site = LG.classify_site(tr, (0.0, 600.0))
    assert site["class"] == "acceleration_lane_drop" and site["n_main_lanes"] == 3


def test_lane_add_and_diverge_are_classified():
    add = (_const(-11.25), lambda s: "onRamp" if s < 200 else "driving", _const(3.75), 0, 600)
    tr = LG.lane_tracks(_layout(MAIN + [add]))
    assert LG.classify_site(tr, (0.0, 600.0))["class"] == "lane_add"
    exit_ = (lambda s: -11.25 - max(0.0, (s - 300) / 10), _const("offRamp"), _const(3.75), 100, 500)
    tr = LG.lane_tracks(_layout(MAIN + [exit_]))
    assert LG.classify_site(tr, (0.0, 600.0))["class"] == "diverge"


def test_empty_map_lane_is_not_a_main_lane():
    # a fourth map lane exists throughout but is only used from s = 300 on (hatched before): not a main lane
    fourth = (_const(-11.25), _const("driving"), _const(3.75), 0, 600)
    tr = LG.lane_tracks(_layout(MAIN + [fourth]))
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 600, 40000)
    d = rng.choice([0.0, -3.75, -7.5, -11.25], len(s))
    keep = ~((d == -11.25) & (s < 300))
    occ = LG.track_occupancy(s[keep], d[keep] + rng.normal(0, 0.3, keep.sum()), tr)
    site = LG.classify_site(tr, (0.0, 600.0), occupancy=occ)
    assert site["n_main_lanes"] == 3 and site["aux_s"][0] >= 290


def test_assign_lanes_geometric_convention_and_hysteresis():
    ramp = (_const(-11.25), _const("onRamp"), lambda s: 3.75 if s < 400 else max(3.75 - (s - 400) / 40, 0.0), 0, 550)
    tr = LG.lane_tracks(_layout(MAIN + [ramp]))
    site = LG.classify_site(tr, (0.0, 600.0))
    s = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    d = np.array([0.1, -3.6, -7.4, -11.0, -30.0])
    assert list(LG.assign_lanes_geometric(s, d, tr, site)) == [3, 2, 1, 0, -1]
    # a vehicle wobbling around the boundary between lanes 1 and 0 keeps lane 1 inside the hysteresis band
    s = np.full(5, 200.0)
    d = np.array([-8.5, -9.3, -9.45, -9.3, -9.5])
    lanes = LG.assign_lanes_geometric(s, d, tr, site, ids=np.zeros(5), hysteresis_m=0.3)
    assert (lanes == 1).all()


def test_check_labels_detects_merged_and_duplicated_labels():
    rng = np.random.default_rng(1)
    n = 6000
    s = rng.uniform(0, 300, n)
    true_lane = rng.integers(0, 3, n)
    d = -3.75 * true_lane + rng.normal(0, 0.25, n)
    labels = np.where(true_lane == 2, 1, true_lane)  # provider merged lanes 1 and 2 into label 1
    out = LG.check_labels(s, d, labels, bin_m=100.0)
    assert out[out["label"] == 1]["bimodal"].all() and not out[out["label"] == 0]["bimodal"].any()
    labels2 = np.where((true_lane == 0) & (rng.random(n) < 0.5), 9, true_lane)  # one lane split into labels 0 and 9
    out2 = LG.check_labels(s, d, labels2, bin_m=100.0)
    assert (out2["same_as"] != "").any()


def test_layout_from_trajectories_finds_lane_centres():
    rng = np.random.default_rng(2)
    s = rng.uniform(0, 200, 30000)
    d = rng.choice([1.8, -1.9, -5.6], len(s)) + rng.normal(0, 0.3, len(s))
    lay = LG.layout_from_trajectories(s, d, bin_m=50.0)
    for _, g in lay.groupby("section"):
        assert len(g) == 3 and np.allclose(np.sort(g["d_centre"]), [-5.6, -1.9, 1.8], atol=0.15)
