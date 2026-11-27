# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Camera views and the HGV offset per view (``class_offset_empirical_view``)."""

import numpy as np
import pytest

from trajlab.processing.perspective import views as V


def _road(steps=((0, 600, 0.0), (600, 1200, 1.5), (1200, 1800, 2.8)), seed=0, n_car=60000, n_hgv=12000):
    """Three lanes (centres 2.0, 5.75, 9.5 m); HGVs in lane 1 with an offset that steps along s."""
    rng = np.random.default_rng(seed)
    sc = rng.uniform(0, 1800, n_car)
    dc = 2.0 + 3.75 * rng.choice(3, n_car, p=[0.3, 0.4, 0.3]) + rng.normal(0, 0.3, n_car)
    sh = rng.uniform(0, 1800, n_hgv)
    off = np.select([(sh >= a) & (sh < b) for a, b, _ in steps], [o for *_, o in steps])
    dh = 2.0 + off + rng.normal(0, 0.35, n_hgv)
    s, d = np.r_[sc, sh], np.r_[dc, dh]
    car = np.r_[np.ones(n_car, bool), np.zeros(n_hgv, bool)]
    return s, d, car, ~car


def test_band_detects_the_offset_steps_and_unwraps_beyond_half_a_lane():
    s, d, car, hgv = _road()
    prof = V.hgv_band_profile(s, d, car, hgv, 3)
    off = V.unwrap_band(prof, 3)
    bounds = V.band_boundaries(prof, off)
    assert len(bounds) == 2
    assert bounds[0] == pytest.approx(600, abs=50) and bounds[1] == pytest.approx(1200, abs=50)
    lev = [np.nanmedian(off[V.view_index(prof["centre"], bounds) == v]) for v in range(3)]
    assert lev == pytest.approx([0.0, 1.5, 2.8], abs=0.15)  # 2.8 m > dmu / 2: unwrapped, not read as lane 2


def test_constant_offset_gives_one_view():
    s, d, car, hgv = _road(steps=((0, 1800, 1.2),))
    prof = V.hgv_band_profile(s, d, car, hgv, 3)
    assert V.band_boundaries(prof, V.unwrap_band(prof, 3)) == []


def test_view_shift_blends_linearly_around_the_boundaries():
    s = np.array([0.0, 575.0, 600.0, 625.0, 1000.0])
    out = V.view_shift(s, [600.0], [0.0, 2.0], blend_m=25.0)
    assert out == pytest.approx([0.0, 0.0, 1.0, 2.0, 2.0])
    assert V.view_shift(s, [], [1.3]) == pytest.approx(np.full(5, 1.3))


def test_seam_evidence_finds_track_ends_inside_the_section():
    rng = np.random.default_rng(1)
    ids, t, s, d = [], [], [], []
    for vid in range(200):  # every track ends at 900 m and a new one starts at 950 m (hand-over gap)
        for part, (a, b) in enumerate(((0, 900), (950, 1800))):
            x = np.arange(a, b, 3.0)
            ids += [2 * vid + part] * len(x)
            t += list(vid * 100 + x / 30.0)
            s += list(x)
            d += list(2.0 + rng.normal(0, 0.02, len(x)))
    ev = V.seam_evidence(np.array(ids), np.array(t), np.array(s), np.array(d))
    seams = V.seam_boundaries(ev)
    assert len(seams) == 1 and seams[0] == pytest.approx(925, abs=40)


def test_pipeline_option_estimates_and_reuses_offsets_per_view():
    """End to end on the synthetic hgv_lanes road with a constant offset: one view, offset ~ +1.6 m; the
    fixed-offset path reproduces the positions."""
    import contextlib
    import io
    import warnings

    import trajlab

    from tests.scenarios import degraded_scenario

    sc, _ = degraded_scenario("hgv_lanes", 0, 1.6)
    base = {"kinematics": {"method": "savgol"}, "resampling": {"rate_hz": None}, "surroundings": {"enabled": False},
            "lanes": {"enabled": False}, "lane_change": {"enabled": False}}  # fmt: skip
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        a = trajlab.run_pipeline(sc.gdf, sc.ref_line, trajlab.PipelineConfig.from_dict(
            {**base, "perspective": {"correction": "class_offset_empirical_view"}}))  # fmt: skip
        meta = trajlab.run_metadata(a)["perspective"]
        b = trajlab.run_pipeline(sc.gdf, sc.ref_line, trajlab.PipelineConfig.from_dict({**base, "perspective": {
            "correction": "class_offset_empirical_view", "view_boundaries_m": meta["view_boundaries_m"],
            "view_offsets_m": meta["offset_view_m"]}}))  # fmt: skip
    assert all(o == pytest.approx(1.6, abs=0.3) for o in meta["offset_view_m"])
    assert np.allclose(a["pos_lat"].to_numpy(), b["pos_lat"].to_numpy(), atol=1e-6)
