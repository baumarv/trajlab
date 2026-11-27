# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Track-end options: filter padding and unconditional trim of the track ends; both off by
default, the default output unchanged."""

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.config import MontaninoPunzoConfig
from trajlab.processing.pipeline import trim_track_ends_fixed
from trajlab.processing.kinematics.montanino_punzo import mp_lowpass_speed


def test_options_are_off_by_default():
    mp = MontaninoPunzoConfig()
    assert mp.filter_padlen_sec is None and mp.trim_track_ends_fixed_sec is None
    assert mp.reconstruction_params()["filter_padlen_s"] is None


def test_default_padding_is_the_scipy_default():
    v = 20 + np.random.default_rng(0).normal(0, 0.5, 300)
    assert np.array_equal(mp_lowpass_speed(v, 10.0, 0.5, 1), mp_lowpass_speed(v, 10.0, 0.5, 1, padlen_s=0.9))
    assert not np.array_equal(mp_lowpass_speed(v, 10.0, 0.5, 1), mp_lowpass_speed(v, 10.0, 0.5, 1, padlen_s=3.0))


def test_fixed_trim_cuts_both_ends_and_drops_short_tracks():
    t = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(0, 10, 0.1), unit="s")
    df = pd.concat([pd.DataFrame({C.ID: 1, C.TIME: t}), pd.DataFrame({C.ID: 2, C.TIME: t[:30]})], ignore_index=True)
    out = trim_track_ends_fixed(df, 2.0)
    assert set(out[C.ID]) == {1}
    kept = out[C.TIME]
    assert (kept - t[0]).min() >= pd.Timedelta(seconds=2) and (t[-1] - kept).min() >= pd.Timedelta(seconds=2)
    assert len(out) == 100 - 2 * 20


def test_gust_edge_method_is_off_by_default_pinned_in_ant2027_and_validated():
    import pytest

    from trajlab.config.loader import load_preset

    assert MontaninoPunzoConfig().edge_method == "pad"
    assert load_preset("ant2027").kinematics.mp.edge_method == "pad"
    with pytest.raises(ValueError):
        MontaninoPunzoConfig(edge_method="other")
    v = 20 + np.random.default_rng(1).normal(0, 0.5, 300)
    g = mp_lowpass_speed(v, 10.0, 0.5, 1, edge_method="gust")
    assert not np.array_equal(g, mp_lowpass_speed(v, 10.0, 0.5, 1))
    assert abs(g.sum() - v.sum()) < 1e-6  # distance kept as with the default
