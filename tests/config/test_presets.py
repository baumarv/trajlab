# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Every shipped preset is a valid partial PipelineConfig; the paper preset is the exact ANT 2027 chain v3."""

import json

import trajlab
from trajlab.config import loader as presets


def test_presets_load_and_validate():
    names = trajlab.list_presets()
    assert {"default", "drone_hgv_paper", "drone_topdown", "roadside_camera"} <= set(names)
    for name in names:
        assert trajlab.validate_config(trajlab.preset_dict(name)) == [], name
        trajlab.load_preset(name)


def test_paper_preset_is_the_paper_chain_v3():
    c = trajlab.load_preset("drone_hgv_paper")
    assert c.perspective.correction == "class_offset_empirical_view" and c.perspective.view_robust_reading
    assert c.lanes.assignment_method == "hmm" and c.lanes.hmm.conflict_damping and c.lanes.hmm.min_aux_zone_m == 50.0
    assert c.kinematics.method == "montanino_punzo" and c.kinematics.mp.trim_track_ends_sec == 2.0
    assert c.stitching.enabled and len(c.stitching.stages) == 5  # five-stage cascade incl. the hand-over stage
    assert c.stitching.stages[-1]["max_gap_sec"] == 16.0 and c.resampling.rate_hz is None


def test_site_settings_and_overrides_are_merged():
    site = {"lanes": {"n_main_lanes": 2, "auxiliary_lane_zones": [{"lon_start": 100.0, "lon_end": 300.0}]}}
    c = trajlab.load_preset("drone_hgv_paper", site=site, resampling={"rate_hz": 10.0})
    assert c.lanes.n_main_lanes == 2 and len(c.lanes.auxiliary_lane_zones) == 1
    assert c.lanes.assignment_method == "hmm" and c.resampling.rate_hz == 10.0


def test_site_config_from_reader_attrs():
    import pandas as pd

    df = pd.DataFrame({"id": [1]})
    df.attrs.update({"n_lanes": 4, "auxiliary_lane_zones": [{"lon_start": 0.0, "lon_end": 50.0}]})
    assert presets.site_config_from_attrs(df) == {
        "lanes": {"n_main_lanes": 4, "auxiliary_lane_zones": [{"lon_start": 0.0, "lon_end": 50.0}]}
    }
    assert presets.site_config_from_attrs(pd.DataFrame()) == {}


def test_preset_files_are_plain_json():
    for name in trajlab.list_presets():
        data = json.loads(json.dumps(trajlab.preset_dict(name)))
        assert isinstance(data, dict)
