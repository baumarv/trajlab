# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The lateral-speed noise of lane keepers (``compute_lateral_speed_noise``) on synthetic tracks with known noise."""

import numpy as np
import pandas as pd
import pytest

from trajlab import conventions as C
from trajlab.analysis.quality.lateral_speed_noise import compute_lateral_speed_noise
from trajlab.config import LaneChangeConfig

RATE_HZ = 10.0
DURATION_S = 60.0


def _vehicle(vehicle_id, pos_lat, lanes):
    """One vehicle at 10 Hz with the given lateral positions [m] and lane labels."""
    t = pd.Timestamp("2005-04-13 16:00") + pd.to_timedelta(np.arange(len(pos_lat)) / RATE_HZ, unit="s")
    return pd.DataFrame({C.ID: vehicle_id, C.TIME: t, C.POS_LAT: pos_lat, C.LANE_FIXED: lanes})


@pytest.fixture
def lane_keepers_with_white_noise():
    """Ten lane keepers with white lateral noise of 0.05 m and one vehicle that changes lane with a 1 m/s drift."""
    rng = np.random.default_rng(0)
    n = int(DURATION_S * RATE_HZ)
    keepers = [_vehicle(i, 2.0 + rng.normal(0.0, 0.05, n), np.ones(n, int)) for i in range(10)]
    drift = 2.0 + np.clip(np.arange(n) / RATE_HZ - 30.0, 0.0, 3.5)
    changer = _vehicle(99, drift, np.where(drift > 3.75, 2, 1))
    return pd.concat([*keepers, changer], ignore_index=True)


def test_only_vehicles_without_a_label_change_count_as_lane_keepers(lane_keepers_with_white_noise):
    noise = compute_lateral_speed_noise(lane_keepers_with_white_noise)
    assert noise.n_vehicles == 11 and noise.n_lane_keepers == 10
    assert noise.n_samples == 10 * int(DURATION_S * RATE_HZ)


def test_noise_quantile_lies_above_a_threshold_that_lane_keepers_exceed(lane_keepers_with_white_noise):
    noise = compute_lateral_speed_noise(lane_keepers_with_white_noise, LaneChangeConfig(lat_speed_threshold_mps=0.1))
    # white noise of 0.05 m at 10 Hz differentiates to about 0.35 m/s; median filter and SEWMA damp it
    assert 0.1 < noise.speed_mps < 0.4
    assert noise.share_above_threshold > 0.05 and noise.threshold_mps == 0.1
    raised = compute_lateral_speed_noise(
        lane_keepers_with_white_noise, LaneChangeConfig(lat_speed_threshold_mps=noise.speed_mps)
    )
    assert raised.share_above_threshold == pytest.approx(0.05, abs=0.002)


def test_noise_free_lane_keepers_have_no_lateral_speed():
    n = int(DURATION_S * RATE_HZ)
    noise = compute_lateral_speed_noise(_vehicle(1, np.full(n, 2.0), np.ones(n, int)), quantile=0.99)
    assert noise.speed_mps == pytest.approx(0.0, abs=1e-12) and noise.share_above_threshold == 0.0


def test_without_lane_keepers_the_noise_is_not_defined():
    n = int(DURATION_S * RATE_HZ)
    noise = compute_lateral_speed_noise(_vehicle(1, np.full(n, 2.0), np.repeat([1, 2], n // 2)))
    assert noise.n_lane_keepers == 0 and np.isnan(noise.speed_mps)


def test_a_quantile_outside_zero_and_one_is_rejected():
    with pytest.raises(ValueError, match="quantile"):
        compute_lateral_speed_noise(_vehicle(1, np.zeros(10), np.ones(10, int)), quantile=95)
