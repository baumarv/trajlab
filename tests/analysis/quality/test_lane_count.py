# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The lane check before a run: lanes seen in the lateral occupancy against the configured layout."""

import warnings

import numpy as np
import pandas as pd
import pytest

from trajlab.analysis.quality.lane_count import detect_unconfigured_lanes
from trajlab.road_layout import AuxLaneZone, LaneLayout

LANES_M = (2.0, 5.6, 9.2, 12.8)


def _road(aux_from_m=200.0, aux_to_m=400.0, shift_from_m=None, seed=0):
    """Four lanes along 600 m, an auxiliary lane right of lane 1 between ``aux_from_m`` and ``aux_to_m``."""
    rng = np.random.default_rng(seed)
    lon = rng.uniform(0.0, 600.0, 60000)
    lat = np.asarray(LANES_M)[rng.integers(0, 4, lon.size)] + rng.normal(0.0, 0.35, lon.size)
    on_aux = (lon >= aux_from_m) & (lon < aux_to_m) & (rng.random(lon.size) < 0.15)
    lat[on_aux] = -1.6 + rng.normal(0.0, 0.35, on_aux.sum())
    if shift_from_m is not None:  # a lateral shift of the whole cross-section (camera hand-over)
        lat[lon >= shift_from_m] += 1.5
    return pd.DataFrame({"pos_lon": lon, "pos_lat": lat, "mm": 60.0 + lon / 1609.344})


def test_a_missing_auxiliary_zone_is_named_in_miles():
    with pytest.warns(UserWarning, match=r"MM 60\.1"):
        table = detect_unconfigured_lanes(_road(), LaneLayout(n_main_lanes=4), section_m=200.0, mile_col="mm")
    assert table["n_lanes_observed"].tolist() == [4, 5, 4]
    assert table["excess"].tolist() == [False, True, False]


def test_a_configured_auxiliary_zone_gives_no_warning():
    layout = LaneLayout(n_main_lanes=4, auxiliary_lane_zones=[AuxLaneZone(200.0, 400.0, "weaving")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = detect_unconfigured_lanes(_road(), layout, section_m=200.0)
    assert table["n_lanes_configured"].tolist() == [4, 5, 4] and not table["excess"].any()


def test_a_lateral_shift_of_all_lanes_adds_no_lane():
    shifted = _road(aux_from_m=0.0, aux_to_m=0.0, shift_from_m=290.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = detect_unconfigured_lanes(shifted, LaneLayout(n_main_lanes=4), section_m=200.0)
    assert table["n_lanes_observed"].tolist() == [4, 4, 4]
