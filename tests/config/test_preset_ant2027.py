# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The pinned ANT 2027 preset equals the published chain configuration and pins the recommended options."""

import dataclasses

import trajlab


def test_ant2027_preset_equals_drone_hgv_paper():
    a = dataclasses.asdict(trajlab.load_preset("ant2027", site={"lanes": {"n_main_lanes": 3}}))
    b = dataclasses.asdict(trajlab.load_preset("drone_hgv_paper", site={"lanes": {"n_main_lanes": 3}}))
    assert a == b


def test_ant2027_pins_the_recommended_options():
    cfg = trajlab.load_preset("ant2027")
    assert cfg.kinematics.method == "montanino_punzo" and cfg.kinematics.reconstruction is None
    assert cfg.kinematics.mp.lowpass_cutoff_hz == 0.5 and cfg.kinematics.mp.trim_track_ends_sec == 2.0
    assert cfg.alignment.enabled is True
