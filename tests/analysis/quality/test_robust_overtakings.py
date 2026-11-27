# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Label-free order swaps and the label-robust in-lane overtaking indicator."""

import numpy as np
import pandas as pd
import pytest

from trajlab.analysis.quality.lane_metrics import (
    in_lane_overtakings,
    order_swaps,
    robust_in_lane_overtakings,
)

T0 = pd.Timestamp("2023-05-01 12:00:00")


def _track(vid, v, x0, lat, lane, n=200, cls="Car"):
    t = np.arange(n) / 10.0
    return pd.DataFrame({"id": vid, "datum": T0 + pd.to_timedelta(t, unit="s"), "pos_lon": x0 + v * t,
                         "pos_lat": lat, "lane_fixed": lane, "class": cls})  # fmt: skip


def _pair(lat_b=2.0, lane_b=1):
    """Vehicle 2 (30 m/s) passes vehicle 1 (25 m/s, 25 m ahead) after 5 s."""
    # 25.3 m: no exact tie on the 10 Hz grid (the standard indicator misses a swap through an exact tie)
    return pd.concat([_track(1, 25.0, 25.3, 2.0, 1), _track(2, 30.0, 0.0, lat_b, lane_b)], ignore_index=True)


def test_in_lane_swap_counts_for_both_indicators():
    df = _pair()
    sw = order_swaps(df)
    assert len(sw) == 1 and sw["id_ahead"].iloc[0] == 2 and sw["lat_dist_max"].iloc[0] == pytest.approx(0.0)
    rob = robust_in_lane_overtakings(sw, df)
    assert (rob["status"] == "in_lane").sum() == 1
    assert in_lane_overtakings(df)["summary"]["events"] == 1


def test_reassignment_during_the_overlap_hides_the_swap_only_from_the_standard_indicator():
    df = _pair()
    t = (df["datum"] - T0).dt.total_seconds()
    df.loc[(df["id"] == 1) & t.between(4.0, 6.0), "lane_fixed"] = 2  # conflict re-assignment of vehicle 1
    assert in_lane_overtakings(df)["summary"]["events"] == 0
    rob = robust_in_lane_overtakings(order_swaps(df), df)
    assert (rob["status"] == "in_lane").sum() == 1


def test_overtaking_in_the_neighbouring_lane_is_not_in_lane():
    df = _pair(lat_b=5.75, lane_b=2)
    sw = order_swaps(df)
    assert len(sw) == 1 and sw["lat_dist_cross"].iloc[0] == pytest.approx(3.75)
    assert robust_in_lane_overtakings(sw, df)["status"].iloc[0] == "different_lanes"


def test_lane_change_in_the_window_exempts_the_pair():
    df = _pair()
    lc = pd.DataFrame({"id": [2], "time_start": [T0 + pd.Timedelta(seconds=3)],
                       "time_end": [T0 + pd.Timedelta(seconds=4)]})  # fmt: skip
    assert robust_in_lane_overtakings(order_swaps(df), df, lane_changes=lc)["status"].iloc[0] == "exempt_lane_change"


def test_pair_beyond_the_lateral_limit_is_not_a_candidate():
    assert order_swaps(_pair(lat_b=12.0, lane_b=3), max_lateral_m=6.0).empty


@pytest.mark.parametrize("method", ["heuristic", "hmm"])
def test_conflict_resolution_switches(method):
    """Without conflict resolution, lane_fixed equals the unresolved labels, which are the labels of the
    resolved run before its conflict step; both options are off by default."""
    import contextlib
    import io
    import warnings

    import trajlab
    from trajlab.analysis.quality import synthetic_battery as sb

    sc, cfg = sb.family_dense(10.0, 0.3, 0)
    base = {**cfg, "kinematics": {"method": "savgol"}, "resampling": {"rate_hz": None},
            "surroundings": {"enabled": False}}  # fmt: skip
    assert trajlab.PipelineConfig().lanes.resolve_conflicts and not trajlab.PipelineConfig().lanes.keep_unresolved_lane
    lanes = {"assignment_method": method, "keep_unresolved_lane": True}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        on = trajlab.run_pipeline(sc.gdf, sc.ref_line, trajlab.PipelineConfig.from_dict({**base, "lanes": lanes}))
        off = trajlab.run_pipeline(sc.gdf, sc.ref_line, trajlab.PipelineConfig.from_dict(
            {**base, "lanes": {**lanes, "resolve_conflicts": False}}))  # fmt: skip
    assert "lane_fixed_unresolved" in on.columns
    assert (off["lane_fixed"] == off["lane_fixed_unresolved"]).all()
    key = ["id", "datum"]
    a = on.sort_values(key)["lane_fixed_unresolved"].to_numpy()
    b = off.sort_values(key)["lane_fixed"].to_numpy()
    assert (a == b).all()
