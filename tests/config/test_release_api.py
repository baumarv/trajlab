# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Release API: configuration schema and validation, synthetic example data."""

import numpy as np

import trajlab
from trajlab import examples


def test_schema_covers_every_option_with_a_description():
    schema = trajlab.config_schema()
    assert {"perspective", "lanes", "lanes.hmm", "kinematics.mp", "pipeline"} <= set(schema)
    for section, sec in schema.items():
        for name, opt in sec["options"].items():
            assert opt["description"], f"{section}.{name} has no description"
            assert opt["status"] in ("supported", "experimental", "obsolete")
    assert "class_offset_empirical_view" in schema["perspective"]["options"]["correction"]["choices"]


def test_validate_config_reports_problems():
    problems = trajlab.validate_config({"lanes": {"gmm_model": "bogus", "n_lanes": 3}, "foo": {}})
    assert any("gmm_model" in p for p in problems)
    assert any("lanes.n_lanes" in p for p in problems)
    assert any("'foo'" in p for p in problems)
    assert any("experimental" in p for p in trajlab.validate_config({"perspective": {"correction": "joint_gmm"}}))
    assert trajlab.validate_config(trajlab.PipelineConfig().to_dict()) == []


def test_validate_config_accepts_the_keys_that_are_not_pipeline_sections():
    data = {"site": {"name": "x"}, "notes": "free text", "dataset": {"chunk_minutes": 2}, "lanes": {}}
    assert trajlab.validate_config(data) == []


def test_synthetic_example_is_deterministic_and_has_both_directions():
    a, truth = examples.synthetic_motorway_with_truth(duration_s=20.0, seed=3)
    b = examples.synthetic_motorway(duration_s=20.0, seed=3)
    assert a[["id", "utm_x", "utm_y"]].equals(b[["id", "utm_x", "utm_y"]])
    assert set(a["orientation"]) == {1.0, -1.0} and {"Car", "Heavy Vehicle"} <= set(a["class"])
    assert len(truth) == len(a) and set(truth["lane"]) <= {1, 2, 3}


def test_perspective_offsets_are_recovered_per_view():
    raw = examples.synthetic_motorway(duration_s=40.0, seed=0)
    ref_east, _ = trajlab.estimate_ref_lines(raw)
    config = trajlab.load_preset("drone_hgv_paper", site={"lanes": {"n_main_lanes": 3}})
    out = trajlab.run_pipeline(raw[raw["orientation"] > 0], ref_east, config)
    meta = trajlab.run_metadata(out)["perspective"]
    assert len(meta["offset_view_m"]) == 2
    assert np.allclose(meta["offset_view_m"], [0.4, 1.5], atol=0.15)
