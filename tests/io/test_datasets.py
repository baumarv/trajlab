# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""exiD lanelet -> lane mapping on a constructed layout (M3.3)."""

import numpy as np
import pandas as pd

from trajlab.io import readers as ds


def _layout(seed: int = 0) -> pd.DataFrame:
    """Two main lanes (centres 2 and 5.75 m), each split into two lanelets at s = 200 m;
    an auxiliary lane (-1.75 m) between s = 100 and 300 m; a separate road at -15 m."""
    rng = np.random.default_rng(seed)
    rows = []

    def add(lanelet, lat, s0, s1, n=6000):
        s = rng.uniform(s0, s1, n)
        rows.append(pd.DataFrame({"pos_lon": s, "pos_lat": lat + rng.normal(0, 0.3, n), "lanelet_id": lanelet}))

    add(11, 2.0, 0, 200)
    add(12, 2.0, 200, 400)
    add(21, 5.75, 0, 200)
    add(22, 5.75, 200, 400)
    add(30, -1.75, 100, 300)
    add(40, -15.0, 0, 400)
    return pd.concat(rows, ignore_index=True)


def test_lanelets_map_to_main_aux_and_unevaluated():
    m = ds.map_exid_lanes(_layout())
    assert m.n_main_lanes == 2 and not m.excluded
    assert {k: m.lanelet_lane[k] for k in (11, 12, 21, 22, 30, 40)} == {11: 1, 12: 1, 21: 2, 22: 2, 30: 0, 40: -1}
    assert len(m.zones) == 1
    assert m.zones[0]["lon_start"] <= 110 and m.zones[0]["lon_end"] >= 290


def test_overlapping_lanes_are_ambiguous():
    df = _layout()
    # Lanelet 22 spreads over both lanes for half of its length (10-90 % range reaches into lane 1).
    wide = (df["lanelet_id"] == 22) & (df["pos_lon"] > 250)
    df.loc[wide, "pos_lat"] = 5.75 + np.random.default_rng(1).normal(0, 3.0, wide.sum())
    m = ds.map_exid_lanes(df)
    assert m.excluded and "overlap" in m.reason


def test_ground_truth_outside_zone_is_not_evaluated():
    m = ds.map_exid_lanes(_layout())
    out = pd.DataFrame(
        {"id": 1, "datum": pd.date_range("2024-01-01", periods=3, freq="100ms"), "pos_lon": [150.0, 350.0, 150.0],
         "lanelet_id": [30, 30, 12]}
    )  # fmt: skip
    assert ds.exid_ground_truth(out, m)["lane_gt"].tolist() == [0, -1, 1]
