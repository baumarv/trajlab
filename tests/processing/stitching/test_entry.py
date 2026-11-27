# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of step 04 runs without a configuration; its default stages are those of the paper preset."""

import numpy as np
import pandas as pd
import pytest

import trajlab
from trajlab.processing.stitching import PAPER_STAGES, impute_trajectories, stitch_fragments


def _fragment(vid, t0, s0, v, d, n=30, fs=10.0):
    """Straight fragment with ``n`` samples at ``fs`` Hz, speed ``v`` [m/s], lateral position ``d`` [m]."""
    t = np.arange(n) / fs
    datum = pd.Timestamp("2024-01-01") + pd.to_timedelta(t0 + t, unit="s")
    return pd.DataFrame({"id": vid, "datum": datum, "pos_lon": s0 + v * t, "pos_lat": d, "speed": v * 3.6,
                         "length": 4.5, "class": "Car"})  # fmt: skip


def test_paper_stages_equal_the_preset():
    assert [dict(s) for s in PAPER_STAGES] == trajlab.preset_dict("drone_hgv_paper")["stitching"]["stages"]


def test_stitch_fragments_without_config():
    # one vehicle split by a 1 s gap, and a second vehicle in another lane
    df = pd.concat(
        [_fragment(1, 0.0, 0.0, 30.0, 5.0), _fragment(2, 3.9, 117.0, 30.0, 5.0), _fragment(3, 0.0, 10.0, 25.0, 8.5)],
        ignore_index=True,
    )
    result = stitch_fragments(df, bridge_joints=True)
    assert result.tracks["id"].nunique() == 2
    assert len(result.links) == 1 and "stage" in result.links.columns
    assert "fragment_id" in result.tracks.columns
    regridded = impute_trajectories(result.tracks, fps=10, max_gap_sec=3.0)
    assert regridded["id"].nunique() == 2


def test_stitch_fragments_names_a_missing_column():
    with pytest.raises(ValueError, match="stitch_fragments requires column `pos_lat`"):
        stitch_fragments(_fragment(1, 0.0, 0.0, 30.0, 5.0).drop(columns="pos_lat"))
