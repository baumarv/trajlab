# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Degradation of clean trajectories: target sigma and correlation time are reproduced."""

import numpy as np
import pandas as pd
import pytest

from trajlab.analysis.quality import degradation as D
from trajlab.io.synthetic import ORIGIN, Vehicle, make_scenario


def _corr_time(e: np.ndarray, dt: float) -> float:
    phi = np.corrcoef(e[:-1], e[1:])[0, 1]
    return -dt / np.log(phi)


@pytest.mark.parametrize("dt, tau", [(1 / 30, 1.5), (1 / 25, 0.5), (0.1, 3.0)])
def test_ar1_noise_reproduces_sigma_and_correlation_time(dt, tau):
    rng = np.random.default_rng(1)
    sigmas, taus = [], []
    for _ in range(20):
        e = D.ar1_noise(int(600 / dt), dt, 0.15, tau, rng)
        sigmas.append(e.std())
        taus.append(_corr_time(e, dt))
    assert np.mean(sigmas) == pytest.approx(0.15, rel=0.10)
    assert np.mean(taus) == pytest.approx(tau, rel=0.20)


def _straight(n_vehicles=3, classes=("Car", "Heavy Vehicle", "Car")):
    vehicles = [Vehicle(id=i + 1, lane=1 + i % 3, x0=50.0 * i, speed=25.0, vclass=classes[i % len(classes)])
                for i in range(n_vehicles)]  # fmt: skip
    return make_scenario(vehicles, road_length=1500.0, duration_s=50.0, fps=25.0)


def test_degrade_lateral_noise_on_a_straight_road():
    sc = _straight()
    model = D.ErrorModel(sigma_lat_m=0.2, tau_lat_s=1.0, sigma_lon_m=0.0, outlier_rate_per_s=0.0)
    out = D.degrade(sc.gdf, model, seed=3)
    clean = sc.gdf.sort_values(["id", "datum"])
    dy = out.geometry.y.to_numpy() - clean.geometry.y.to_numpy()  # road along +x: y is lateral
    dx = out.geometry.x.to_numpy() - clean.geometry.x.to_numpy()
    assert dy.std() == pytest.approx(0.2, rel=0.25)
    assert np.abs(dx).max() < 1e-9
    assert (out["class"].to_numpy() == clean["class"].to_numpy()).all()


def test_degrade_is_deterministic_and_keeps_labels():
    sc = _straight()
    a = D.degrade(sc.gdf, D.ErrorModel(), seed=7)
    b = D.degrade(sc.gdf, D.ErrorModel(), seed=7)
    np.testing.assert_array_equal(a.geometry.x.to_numpy(), b.geometry.x.to_numpy())
    c = D.degrade(sc.gdf, D.ErrorModel(), seed=8)
    assert np.abs(a.geometry.x.to_numpy() - c.geometry.x.to_numpy()).max() > 0.01


def test_perspective_offset_only_for_hgvs():
    sc = _straight()
    model = D.ErrorModel(sigma_lat_m=0.0, sigma_lon_m=0.0, outlier_rate_per_s=0.0, kappa_hgv=0.05, d_c_m=40.0)
    out = D.degrade(sc.gdf, model, seed=0, ref_line=sc.ref_line, perspective=True)
    clean = sc.gdf.sort_values(["id", "datum"])
    dy = pd.Series(out.geometry.y.to_numpy() - clean.geometry.y.to_numpy(), index=clean["class"].to_numpy())
    d_hgv = (clean.loc[clean["class"] == "Heavy Vehicle"].geometry.y - ORIGIN[1]).median()
    assert dy.loc["Car"].abs().max() < 1e-9
    assert dy.loc["Heavy Vehicle"].median() == pytest.approx(0.05 * (d_hgv - 40.0), abs=0.01)


def test_fragmentation_removes_samples():
    sc = _straight()
    model = D.ErrorModel(gaps_per_track_hour=3600.0 / 10.0, gap_length_s=1.0)
    out = D.degrade(sc.gdf, model, seed=0, fragmentation=True)
    assert len(out) < len(sc.gdf)


def test_summarise_noise_checks_row_alignment():
    """Aligned inputs give the plain displacement SDs; misaligned inputs raise instead of pairing wrong rows."""
    sc = _straight()
    model = D.ErrorModel(sigma_lat_m=0.2, tau_lat_s=1.0, sigma_lon_m=0.1, outlier_rate_per_s=0.0)
    out = D.degrade(sc.gdf, model, seed=3)
    clean = sc.gdf.sort_values(["id", "datum"])
    s = D.summarise_noise(clean, out)
    assert s == {
        "sigma_x": float(pd.Series(out.geometry.x.to_numpy() - clean.geometry.x.to_numpy()).std()),
        "sigma_y": float(pd.Series(out.geometry.y.to_numpy() - clean.geometry.y.to_numpy()).std()),
    }
    with pytest.raises(ValueError, match="row-aligned"):
        D.summarise_noise(clean.sample(frac=1.0, random_state=0), out)
    frag = D.degrade(sc.gdf, D.ErrorModel(gaps_per_track_hour=360.0, gap_length_s=1.0), seed=0, fragmentation=True)
    with pytest.raises(ValueError, match="row-aligned"):
        D.summarise_noise(clean, frag)
