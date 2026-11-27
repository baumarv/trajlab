# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Detector interval bounds of the HMM at microsecond resolution (the published chains).

At 29.97 Hz the sample times carry sub-microsecond parts. The ANT 2027 chain converted each
bound with ``np.datetime64(Timestamp)``, which truncates to microseconds, so the last sample of an interval lies
outside it. A nanosecond version of the bounds changed lane labels of one campaign (2-26 samples per
direction); this test keeps the published semantics.
"""

import numpy as np
import pandas as pd

from trajlab.processing.lanes.hmm import _event_direction, _interval_bounds


def _intervals(t0, t1, direction=1):
    return pd.DataFrame({"time_start": [t0], "time_end": [t1], "lc_direction": [direction]})


def test_bounds_are_truncated_to_microseconds():
    t1 = pd.Timestamp("2022-11-15 10:00:00.033366700")
    _, end = _interval_bounds(_intervals(pd.Timestamp("2022-11-15 10:00:00"), t1))
    assert end.dtype == np.dtype("datetime64[us]")
    assert end[0] == np.datetime64("2022-11-15T10:00:00.033366")


def test_end_sample_with_sub_microsecond_part_is_outside():
    times = pd.Series(pd.date_range("2022-11-15 10:00:00", periods=4, freq=pd.Timedelta(nanoseconds=33366700)))
    iv = _intervals(times.iloc[0], times.iloc[2])
    out = _event_direction(times.to_numpy(), iv)
    # the end sample (index 2, ...066733400 ns) is truncated away; samples on a whole microsecond stay inside
    assert out.tolist() == [1, 1, 0, 0]


def test_whole_microsecond_end_sample_is_inside():
    times = pd.Series(pd.date_range("2022-11-15 10:00:00", periods=4, freq="100ms"))
    out = _event_direction(times.to_numpy(), _intervals(times.iloc[0], times.iloc[2]))
    assert out.tolist() == [1, 1, 1, 0]
