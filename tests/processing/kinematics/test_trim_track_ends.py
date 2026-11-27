# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Cutting track ends that M&P Step 1 left outside its outlier bounds."""

import numpy as np
import pandas as pd

import trajlab
from trajlab.processing.pipeline import trim_track_ends


def _track(vid, a):
    t = pd.Timestamp("2023-06-15") + pd.to_timedelta(np.arange(len(a)) * 0.1, unit="s")
    return pd.DataFrame({"id": vid, "datum": t, "acceleration": a, "pos_lon": np.arange(len(a)) * 3.0})


def test_cuts_only_up_to_the_deepest_end_outlier_within_the_depth():
    a = np.zeros(100)
    a[[0, 3]] = [-12.0, 9.0]  # start: deepest outlier at 0.3 s
    a[-1] = 6.0  # end: last row
    a[50] = -20.0  # interior: never touched
    b = np.zeros(100)
    b[40] = 9.0  # 4 s from the start: outside the depth
    df = pd.concat([_track(1, a), _track(2, b)], ignore_index=True)
    out, rep = trim_track_ends(df, 2.0, -8.0, 5.0)
    t1 = out[out["id"] == 1]
    assert len(t1) == 100 - 4 - 1
    assert t1["acceleration"].iloc[0] == 0.0 and (t1["acceleration"] == -20.0).any()
    assert len(out[out["id"] == 2]) == 100
    assert rep == {"rows_removed": 5, "ends_cut": 2, "tracks_removed": 0}
    assert out.index.is_monotonic_increasing


def test_option_default_and_off():
    assert trajlab.PipelineConfig().kinematics.mp.trim_track_ends_sec == 2.0  # default since 1.0
    cfg = trajlab.PipelineConfig.from_dict({"kinematics": {"mp": {"trim_track_ends_sec": None}}})
    assert cfg.kinematics.mp.trim_track_ends_sec is None


def test_pipeline_cuts_track_ends_without_resampling():
    """The option acts in the kinematics step, so it also works when resampling is off (paper chain)."""
    from trajlab.processing.pipeline import PipelineContext, _run_kinematics  # noqa: F401
    import geopandas as gpd
    from shapely.geometry import Point

    t = pd.Timestamp("2023-06-15") + pd.to_timedelta(np.arange(300) * 0.1, unit="s")
    x = 30.0 * np.arange(300) * 0.1
    x[1] += 1.5  # outlier at the start: Step 1 cannot move the first positions
    df = gpd.GeoDataFrame({"id": 1, "datum": t, "pos_lon": x, "pos_lat": 2.0, "class": "Car"},
                          geometry=[Point(v, 2.0) for v in x], crs="EPSG:25832")  # fmt: skip
    cfg = trajlab.PipelineConfig.from_dict(
        {"kinematics": {"method": "montanino_punzo", "mp": {"trim_track_ends_sec": 2.0}}}
    )
    ctx = PipelineContext(ref_line=None) if "ref_line" in PipelineContext.__dataclass_fields__ else PipelineContext()
    out = _run_kinematics(df, cfg, ctx)
    a = out["acceleration"].to_numpy()
    assert ((a >= -8.0) & (a <= 5.0))[:20].all()
    assert len(out) < len(df) and ctx.artifacts["mp_counters"]["trim_track_ends"]["ends_cut"] >= 1
