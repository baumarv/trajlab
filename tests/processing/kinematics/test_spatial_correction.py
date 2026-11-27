# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Spatially fixed position error: time-half cross-validation, minimum data, flag."""

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.config import PipelineConfig
from trajlab.processing.kinematics.spatial_correction import (
    STATUS_CORRECTED,
    STATUS_LITTLE_DATA,
    STATUS_NOT_REPRODUCIBLE,
    apply_spatial_correction,
    estimate_spatial_bias,
)


def _error(s):
    return 0.3 * np.sin(2 * np.pi * s / 25.0)  # in the noise band (period below 1 s at 25-35 m/s)


def _frame(n_per_lane=(60, 60), seed=0):
    """Vehicles at 25-35 m/s over 400 m, sampled at 10 Hz; lane 1 carries the fixed error, lane 2 only white noise."""
    rng = np.random.default_rng(seed)
    rows, vid = [], 0
    for lane, n in zip((1, 2), n_per_lane):
        for i in range(n):
            v = rng.uniform(25.0, 35.0)
            t = np.arange(0, 400 / v, 0.1)
            s_true = rng.uniform(0, 3) + v * t
            err = _error(s_true) if lane == 1 else 0.0
            rows.append(pd.DataFrame({C.ID: vid, C.TIME: pd.Timestamp("2023-05-01") + pd.to_timedelta(5.0 * i + t, unit="s"),  # noqa: E501
                                      C.POS_LON: s_true + err + rng.normal(0, 0.05, len(t)), C.POS_LAT: 1.75 + 3.5 * (lane - 1) + rng.normal(0, 0.1, len(t)),  # noqa: E501
                                      "lane": lane, "s_true": s_true}))  # fmt: skip
            vid += 1
    return pd.concat(rows, ignore_index=True)


def test_fixed_error_is_corrected_only_where_it_reproduces_over_time():
    df = _frame()
    profiles, lanes = estimate_spatial_bias(df, "lane")
    status = lanes.set_index("lane")["status"]
    assert status[1] == STATUS_CORRECTED and status[2] == STATUS_NOT_REPRODUCIBLE
    assert lanes.set_index("lane").loc[1, ["r2_first_to_second", "r2_second_to_first"]].min() > 0.05
    out = apply_spatial_correction(df, profiles)
    on1 = out["lane"] == 1
    # the profile covers the road where vehicles are at least 2 s from their track ends (here: the view edges)
    assert out.loc[on1, C.SPATIAL_CORRECTED].mean() > 0.6
    fixed = on1 & out[C.SPATIAL_CORRECTED]
    before = np.sqrt(np.mean((df.loc[fixed, C.POS_LON] - df.loc[fixed, "s_true"]) ** 2))
    after = np.sqrt(np.mean((out.loc[fixed, C.POS_LON] - out.loc[fixed, "s_true"]) ** 2))
    assert after < 0.5 * before
    assert not out.loc[~on1, C.SPATIAL_CORRECTED].any()
    assert np.array_equal(out.loc[~on1, C.POS_LON].to_numpy(), df.loc[~on1, C.POS_LON].to_numpy())


def test_lane_with_too_little_data_is_not_corrected():
    df = _frame(n_per_lane=(60, 6))
    profiles, lanes = estimate_spatial_bias(df, "lane")
    assert lanes.set_index("lane").loc[2, "status"] == STATUS_LITTLE_DATA
    assert set(profiles.loc[profiles["corrected"], "lane"]) == {1}


def test_option_is_off_by_default():
    assert PipelineConfig().kinematics.spatial_correction is None
