# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The preset ``ngsim`` and its site files are opt-in: the reader, ``site_config_from_attrs`` and
``roadside_camera`` give what they gave before, and ``ngsim`` changes only the options it documents."""

import numpy as np
import pandas as pd

import trajlab
from trajlab.config import load_site, site_pipeline_config
from trajlab.io.readers.ngsim import NGSIM_MAIN_LANES, read_ngsim

#: Sites of NGSIM and their site files.
SITE_FILES = {"i-80": "ngsim_i80", "us-101": "ngsim_us101"}


def _flatten(d, prefix=""):
    """Nested dict -> {"section.option": value}."""
    out = {}
    for key, value in d.items():
        if isinstance(value, dict):
            out.update(_flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def test_ngsim_changes_only_alignment_conflict_resolution_and_threshold_of_roadside_camera():
    roadside = _flatten(trajlab.load_preset("roadside_camera").to_dict())
    ngsim = _flatten(trajlab.load_preset("ngsim").to_dict())
    changed = {key for key in roadside if roadside[key] != ngsim[key]}
    assert changed == {"alignment.enabled", "lanes.resolve_conflicts", "lane_change.lat_speed_threshold_mps"}
    assert not ngsim["alignment.enabled"] and not ngsim["lanes.resolve_conflicts"]
    assert ngsim["lane_change.lat_speed_threshold_mps"] > roadside["lane_change.lat_speed_threshold_mps"]


def test_roadside_camera_is_unchanged():
    assert trajlab.preset_dict("roadside_camera") == {
        "lanes": {
            "gmm_model": "restricted",
            "assignment_method": "hmm",
            "hmm": {"conflict_damping": True, "min_aux_zone_m": 50.0},
        }
    }


def test_site_files_give_the_main_lanes_of_the_reader_and_zones_the_hmm_keeps():
    for site, name in SITE_FILES.items():
        assert load_site(name)["dataset"] == "ngsim"
        config = trajlab.load_preset("ngsim", site=site_pipeline_config(name))
        assert config.lanes.n_main_lanes == NGSIM_MAIN_LANES[site]
        for zone in config.lanes.auxiliary_lane_zones:
            assert zone.lon_end - zone.lon_start >= config.lanes.hmm.min_aux_zone_m


def _us101_file(tmp_path):
    """A small US-101 file: one vehicle per provider lane 1, 6 (auxiliary lane), 7 (on-ramp) and 8 (off-ramp)."""
    lanes_s = {1: (0.0, 2000.0), 6: (620.0, 1300.0), 7: (500.0, 615.0), 8: (1310.0, 1450.0)}  # Local_Y [ft]
    lines = []
    for lane, (y0, y1) in lanes_s.items():
        for k, y in enumerate(np.linspace(y0, y1, 200)):
            lines.append(f"{lane} {k} 200 {1118846980200 + 100 * k} {6 + 12 * lane} {y} 0 0 15 6 2 40 0 {lane} 0 0 0 0")
    path = tmp_path / "us-101" / "trajectories-0750am-0805am.txt"
    path.parent.mkdir()
    path.write_text("\n".join(lines) + "\n")
    return path


def test_reader_and_site_config_from_attrs_still_report_only_the_auxiliary_lane(tmp_path):
    raw = read_ngsim(_us101_file(tmp_path))
    site = trajlab.site_config_from_attrs(raw)
    aux = raw.loc[raw["lane_provider"] == 6, "pos_lon"]
    assert site == {
        "lanes": {
            "n_main_lanes": 5,
            "auxiliary_lane_zones": [
                {"lon_start": float(aux.quantile(0.01)), "lon_end": float(aux.quantile(0.99)), "kind": "acceleration"}
            ],
        }
    }
    assert isinstance(raw, pd.DataFrame) and set(raw["lane_gt"]) == {5, 0, -1}
