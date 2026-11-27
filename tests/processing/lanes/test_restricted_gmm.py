# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Restricted GMM of Chen & Krumm (2010) for the Step 4 lane geometry."""

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

import trajlab
from trajlab.analysis.quality import synthetic_battery as sb
from trajlab.io.synthetic import Vehicle, make_scenario
from trajlab.processing.pipeline import LANE_CENTERS_ARTIFACT, PipelineContext, run_steps
from trajlab.processing.lanes.geometry import fit_restricted_gmm


def test_em_recovers_known_parameters():
    rng = np.random.default_rng(0)
    lab = rng.choice(3, 6000, p=[0.5, 0.3, 0.2])
    y = 2.0 + 3.6 * lab + rng.normal(0.0, 0.3, 6000)
    fit = fit_restricted_gmm(y, 3, eta=3.75)
    assert fit["mu"] == pytest.approx(2.0, abs=0.03)
    assert fit["dmu"] == pytest.approx(3.6, abs=0.03)
    assert fit["sigma2"] == pytest.approx(0.09, rel=0.1)
    np.testing.assert_allclose(fit["weights"], [0.5, 0.3, 0.2], atol=0.02)


def test_em_recovers_the_auxiliary_component():
    rng = np.random.default_rng(1)
    lab = rng.choice(3, 6000, p=[0.5, 0.3, 0.2])
    y = np.r_[2.0 + 3.6 * lab + rng.normal(0.0, 0.3, 6000), rng.normal(-1.5, 0.25, 800)]
    fit = fit_restricted_gmm(y, 3, aux=True)
    assert fit["aux_mean"] == pytest.approx(-1.5, abs=0.05)
    assert fit["aux_var"] == pytest.approx(0.0625, rel=0.2)
    assert fit["aux_weight"] == pytest.approx(800 / 6800, abs=0.02)
    assert fit["mu"] == pytest.approx(2.0, abs=0.05)


def test_prior_holds_the_spacing_when_a_lane_is_almost_empty():
    """With 0.5 % of the points in lane 3 the spacing prior keeps its centre near mu + 2 dmu."""
    rng = np.random.default_rng(2)
    lab = rng.choice(3, 2000, p=[0.6, 0.395, 0.005])
    y = 2.0 + 3.75 * lab + rng.normal(0.0, 0.25, 2000)
    fit = fit_restricted_gmm(y, 3)
    assert fit["means"][2] == pytest.approx(9.5, abs=0.2)


def _sparse_lane_scenario(seed: int = 0, share: float = 0.02):
    """3 lanes, 1000 m, 90 s, 10 Hz, 5 cm noise; lanes 1/2 dense, lane 3 carries ``share`` of the vehicles."""
    rng = np.random.default_rng(seed)
    n3 = max(1, int(round(share * 120)))
    vehicles, vid = [], 1
    for lane, n, speed in ((1, 62 - n3 // 2, 25.0), (2, 58 - (n3 - n3 // 2), 30.0), (3, n3, 35.0)):
        for x0 in np.sort(rng.uniform(-speed * 90.0, 1000.0, n)):
            vehicles.append(Vehicle(id=vid, lane=lane, x0=float(x0), speed=speed))
            vid += 1
    return make_scenario(vehicles, 1000.0, 90.0, 10.0, 0.05, seed)


def _centres(scenario, model: str):
    """Lane centres of Step 4 inside the section (window centre >= 50 m from the data ends) and their errors."""
    config = trajlab.PipelineConfig.from_dict({
        "kinematics": {"method": "savgol"}, "lane_change": {"enabled": False}, "resampling": {"rate_hz": None},
        "surroundings": {"enabled": False}, "lanes": {"gmm_model": model},
    })  # fmt: skip
    context = PipelineContext(ref_line=scenario.ref_line)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        out = run_steps(scenario.gdf.copy(), config, context)
    truth = sb.truth_labels(out, scenario)["lane_gt"].to_numpy()
    true_centre = pd.Series(out["pos_lat"].to_numpy()).groupby(truth).median()
    centres = context.artifacts[LANE_CENTERS_ARTIFACT]
    lo, hi = out["pos_lon"].min() + 50.0, out["pos_lon"].max() - 50.0
    centres = centres[(centres["km_bin"] >= lo) & (centres["km_bin"] <= hi)]
    return centres.assign(error=(centres["center_y"] - centres["lane"].map(true_centre)).abs())


@pytest.mark.parametrize("share", [0.02, 0.01])
def test_restricted_keeps_a_sparse_lane_along_the_section(share):
    """Restricted: three centres within 0.2 m in every window of the section, 5 seeds (the free GMM loses lane 3
    in up to 55 % of the windows here, ``results/p5_gmm_synthetic.md``)."""
    for seed in range(5):
        centres = _centres(_sparse_lane_scenario(seed, share), "restricted")
        assert centres.groupby("km_bin")["lane"].nunique().min() == 3, seed
        assert centres["error"].max() <= 0.2, (seed, centres.groupby("lane")["error"].max().to_dict())


def test_restricted_merge_family_at_10_hz():
    accs = []
    for seed in range(3):
        scenario, cfg = sb.family_merge(10.0, 0.15, seed)
        config = trajlab.PipelineConfig.from_dict(sb._merge_dicts(cfg, {
            "lane_change": {"enabled": False}, "kinematics": {"method": "savgol"}, "lanes": {"gmm_model": "restricted"},
        }))  # fmt: skip
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            out = trajlab.run_pipeline(scenario.gdf, scenario.ref_line, config)
        truth = sb.truth_labels(out, scenario)
        accs.append((out["lane"].to_numpy() == truth["lane_gt"].to_numpy()).mean())
    assert min(accs) >= 0.95, accs


def test_gmm_model_is_validated():
    with pytest.raises(ValueError):
        trajlab.LanesConfig(gmm_model="other")
    assert trajlab.PipelineConfig().lanes.gmm_model == "restricted"
