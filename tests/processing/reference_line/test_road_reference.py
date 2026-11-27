# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""RoadReference and the OpenDRIVE reader on synthetic roads with known geometry."""

import math

import numpy as np

from trajlab.io.opendrive import lane_boundaries, read_opendrive
from trajlab.processing.reference_line.road_reference import RoadReference, lateral_kinematics

XODR = """<?xml version="1.0"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="6"/>
  <road name="test" length="{L}" id="1" junction="-1">
    <planView>
      <geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry>
      <geometry s="100" x="100" y="0" hdg="0" length="100"><spiral curvStart="0" curvEnd="0.002"/></geometry>
      <geometry s="200" x="{x2}" y="{y2}" hdg="{h2}" length="100"><arc curvature="0.002"/></geometry>
    </planView>
    <lanes>
      <laneOffset s="0" a="0" b="0" c="0" d="0"/>
      <laneSection s="0">
        <left><lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></left>
        <center><lane id="0" type="none"/></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0" a="3.75" b="0" c="0" d="0"/></lane>
          <lane id="-2" type="onRamp"><width sOffset="0" a="3.5" b="0" c="0" d="0"/><width sOffset="250" a="3.5"
          b="-0.07" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>
"""


def _clothoid_end(L=100.0, c1=0.002):
    u = np.linspace(0, L, 200001)
    h = c1 * u**2 / (2 * L)
    return 100 + np.trapezoid(np.cos(h), u), np.trapezoid(np.sin(h), u), c1 * L / 2


def _xodr(tmp_path):
    x2, y2, h2 = _clothoid_end()
    p = tmp_path / "t.xodr"
    p.write_text(XODR.format(L=300, x2=x2, y2=y2, h2=h2))
    return read_opendrive(p)


def test_opendrive_geometries_are_continuous_and_curvature_correct(tmp_path):
    roads = _xodr(tmp_path)
    ref = RoadReference.from_opendrive_road(roads["1"], ds=0.5)
    assert abs(ref.length - 300) < 0.6
    steps = np.hypot(np.diff(ref.x), np.diff(ref.y))
    assert steps.max() < 0.55 and steps.min() > 0.45  # no jump between the geometries
    assert abs(ref.curvature_at(50.0)) < 1e-6
    assert abs(ref.curvature_at(150.0) - 0.001) < 5e-5  # half-way along the clothoid
    assert abs(ref.curvature_at(260.0) - 0.002) < 5e-5  # on the arc


def test_lane_boundaries_widths_and_taper(tmp_path):
    b = lane_boundaries(_xodr(tmp_path), ds=1.0)
    ramp = b[b["lane"] == -2]
    assert set(b["type"]) == {"driving", "onRamp"}
    assert np.allclose(ramp.loc[ramp["s"] < 250, "t_outer"], -(3.75 + 3.5), atol=1e-9)
    assert ramp.loc[ramp["s"] >= 299, "width"].max() < 0.1  # tapered to zero at the end
    left = b[b["lane"] == 1]
    assert np.allclose(left["t_outer"], 3.5)


def test_projection_recovers_offset_on_arc_and_clothoid(tmp_path):
    ref = RoadReference.from_opendrive_road(_xodr(tmp_path)["1"], ds=0.25)
    s_true = np.linspace(5, 295, 300)
    d_true = np.sin(s_true / 30.0) * 2.5
    x, y = ref.to_xy(s_true, d_true)
    s, d = ref.project(x, y)
    assert np.abs(s - s_true).max() < 0.02 and np.abs(d - d_true).max() < 0.005


def test_straight_road_equals_cartesian():
    ref = RoadReference.from_samples(np.array([0.0, 500.0]), np.array([0.0, 0.0]), ds=0.5)
    x = np.linspace(1, 499, 50)
    y = np.linspace(-5, 5, 50)
    s, d = ref.project(x, y)
    assert np.allclose(s, x, atol=1e-9) and np.allclose(d, y, atol=1e-9)
    assert np.allclose(ref.kappa, 0.0)


def test_frenet_lateral_acceleration_has_no_centripetal_term():
    # vehicle drives a constant offset on a circle of radius 200 m at 30 m/s: Cartesian lateral acceleration 4.5 m/s2,
    # Frenet lateral acceleration 0
    R, v, dt = 200.0, 30.0, 0.1
    th = np.linspace(0, 1.2, 600)
    ref = RoadReference.from_samples(R * np.sin(th), R - R * np.cos(th), ds=0.25)
    t = np.arange(0, 6, dt)
    s = 10 + v * t
    x, y = ref.to_xy(s, np.full_like(s, 1.75))
    _, d = ref.project(x, y)
    vd, ad = lateral_kinematics(t, d)
    assert np.abs(ad).max() < 0.05 and np.abs(vd).max() < 0.05


def test_from_trajectories_recovers_curved_centreline():
    # three lanes on a curve (radius 400 m), vehicles with lateral noise and one lane change; the estimate must run
    # along the middle lane within a few cm
    rng = np.random.default_rng(0)
    R = 400.0
    th = np.linspace(0, 0.9, 2000)
    truth = RoadReference.from_samples(R * np.sin(th), R - R * np.cos(th), ds=0.5)
    xs, ys = [], []
    for k in range(60):
        lane_d = (-3.75, 0.0, 3.75)[k % 3]
        s = np.linspace(0, truth.length, 400)
        d = lane_d + rng.normal(0, 0.15, len(s))
        if k == 7:
            d = d + 3.75 / (1 + np.exp(-(s - 150) / 10))
        x, y = truth.to_xy(s, d)
        xs.append(x)
        ys.append(y)
    est = RoadReference.from_trajectories(np.concatenate(xs), np.concatenate(ys), bin_m=5.0)
    s_chk = np.linspace(30, truth.length - 30, 50)
    x, y = truth.to_xy(s_chk, np.zeros_like(s_chk))
    _, d = est.project(x, y)
    assert np.abs(d).max() < 0.10  # a few cm along the curve (a principal-axis line misses by metres)
    assert abs(np.median(est.kappa[50:-50]) - 1 / R) < 2e-4


def test_lane_layout_projects_boundaries(tmp_path):
    roads = _xodr(tmp_path)
    ref = RoadReference.from_opendrive_road(roads["1"], ds=0.5)
    lay = ref.lane_layout(lane_boundaries(roads, ds=2.0))
    mid = lay[(lay["lane"] == -1) & (lay["s_ref"].between(20, 280))]
    assert np.allclose(mid["d_centre"], -3.75 / 2, atol=0.01)
    assert math.isclose(float(lay.loc[lay["lane"] == 1, "d_outer"].median()), 3.5, abs_tol=0.01)
