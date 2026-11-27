# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The module paths of ``trajlab.processing`` from before the step subpackages resolve to the new modules."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import trajlab.processing

#: Old module path -> new module path.
OLD_TO_NEW = {
    "trajlab.processing.alignment.reference_line": "trajlab.processing.reference_line.reference_line",
    "trajlab.processing.alignment.road_reference": "trajlab.processing.reference_line.road_reference",
    "trajlab.processing.alignment.projection": "trajlab.processing.reference_line.projection",
    "trajlab.processing.alignment.perspective": "trajlab.processing.perspective.correction",
    "trajlab.processing.alignment.perspective_model": "trajlab.processing.perspective.model",
    "trajlab.processing.alignment.views": "trajlab.processing.perspective.views",
    "trajlab.processing.alignment.joint_offset": "trajlab.processing.perspective.joint_offset",
    "trajlab.processing.alignment.spatial_correction": "trajlab.processing.kinematics.spatial_correction",
    "trajlab.processing.reconstruction": "trajlab.processing.kinematics",
    "trajlab.processing.reconstruction.montanino_punzo": "trajlab.processing.kinematics.montanino_punzo",
    "trajlab.processing.reconstruction.savgol": "trajlab.processing.kinematics.savgol",
    "trajlab.processing.reconstruction.filters": "trajlab.processing.kinematics.filters",
    "trajlab.processing.reconstruction.platoon": "trajlab.processing.kinematics.platoon",
    "trajlab.processing.reconstruction.resampling": "trajlab.processing.surroundings.resampling",
    "trajlab.processing.lane_changes.detector": "trajlab.processing.lane_changes",
    "trajlab.processing._steps.projection": "trajlab.processing.pipeline",
    "trajlab.processing.reference_line._step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.perspective": "trajlab.processing.pipeline",
    "trajlab.processing.perspective._step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.alignment": "trajlab.processing.pipeline",
    "trajlab.processing.alignment._step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.stitching_imputation": "trajlab.processing.pipeline",
    "trajlab.processing.stitching._step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.kinematics": "trajlab.processing.pipeline",
    "trajlab.processing.kinematics._step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.lane_geometry": "trajlab.processing.pipeline",
    "trajlab.processing.lanes._geometry_step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.lane_assignment": "trajlab.processing.pipeline",
    "trajlab.processing.lanes._assignment_step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.lane_change_detection": "trajlab.processing.pipeline",
    "trajlab.processing.lane_changes._step": "trajlab.processing.pipeline",
    "trajlab.processing._steps.output_grid_surroundings": "trajlab.processing.pipeline",
    "trajlab.processing.surroundings._step": "trajlab.processing.pipeline",
}

#: Names of the old modules: their ``__all__`` and the names that moved to another module.
OLD_NAMES = {
    "trajlab.processing.alignment.projection": [
        "EPS",
        "MIN_DIRECTION_DISPLACEMENT_M",
        "align_to_lower_bound",
        "check_pos_lon_increasing",
        "project_onto_centerline",
        "travel_direction_share",
    ],
    "trajlab.processing.alignment.joint_offset": [
        "estimate_joint_offset",
        "profile_diagnosis",
        "profile_log_posterior",
        "right_lane_alpha",
    ],
    "trajlab.processing.reconstruction": [
        "_diff_matrix",
        "_params_for_speed",
        "compute_reconstruction_flags",
        "hampel",
        "kalman_rts",
        "reconstruct_grid",
        "track_kinematics",
        "tv_smooth",
        "validate_reconstruction_spec",
    ],
    "trajlab.processing._steps": ["EPS"],
    "trajlab.processing._steps.perspective": ["PERSPECTIVE_ARTIFACT", "_run_perspective"],
    "trajlab.processing._steps.kinematics": [
        "MP_GRID_ARTIFACT",
        "_run_kinematics",
        "trim_track_ends",
        "trim_track_ends_fixed",
    ],
    "trajlab.processing._steps.lane_geometry": [
        "LANE_CENTERS_ARTIFACT",
        "LANE_GEOMETRY_ARTIFACT",
        "_run_lanes",
        "lane_geometry_diagnostics",
    ],
    "trajlab.processing._steps.lane_change_detection": [
        "EVENTS_ARTIFACT",
        "_run_event_enrichment",
        "enrich_events_with_neighbours",
        "flag_near_road_end",
    ],
    "trajlab.processing._steps.output_grid_surroundings": ["PLATOON_ARTIFACT", "_run_surroundings"],
}

#: Where the names that moved between modules are now.
MOVED_NAMES = {
    ("trajlab.processing.alignment.projection", "align_to_lower_bound"): "trajlab.processing.alignment.road_edge",
    ("trajlab.processing.alignment.projection", "EPS"): "trajlab.processing.alignment.road_edge",
    ("trajlab.processing._steps", "EPS"): "trajlab.processing._common",
    ("trajlab.processing._steps.lane_change_detection", "EVENTS_ARTIFACT"): "trajlab.processing.events.table",
    ("trajlab.processing._steps.lane_change_detection", "flag_near_road_end"): "trajlab.processing.events.table",
    (
        "trajlab.processing._steps.lane_change_detection",
        "enrich_events_with_neighbours",
    ): "trajlab.processing.events.table",
}


@pytest.mark.parametrize("old", sorted(OLD_TO_NEW))
def test_old_path_is_the_new_module(old):
    assert importlib.import_module(old) is importlib.import_module(OLD_TO_NEW[old])


@pytest.mark.parametrize("old", sorted(OLD_NAMES))
def test_old_path_has_its_names(old):
    module = importlib.import_module(old)
    for name in OLD_NAMES[old]:
        assert hasattr(module, name), f"{old}.{name}"
        home = MOVED_NAMES.get((old, name))
        if home is not None:
            assert getattr(module, name) is getattr(importlib.import_module(home), name)


def test_from_imports_of_the_old_packages():
    from trajlab.processing.reconstruction import montanino_punzo
    from trajlab.processing.reconstruction.resampling import _to_ns
    from trajlab.processing.alignment import views
    from trajlab.processing._steps import kinematics

    assert montanino_punzo is importlib.import_module("trajlab.processing.kinematics.montanino_punzo")
    assert _to_ns is importlib.import_module("trajlab.processing.surroundings.resampling")._to_ns
    assert views is importlib.import_module("trajlab.processing.perspective.views")
    assert kinematics is importlib.import_module("trajlab.processing.kinematics._step")


def test_attribute_access_after_import_of_an_old_path():
    import trajlab.processing.alignment.projection

    assert trajlab.processing.alignment.projection is importlib.import_module(
        "trajlab.processing.reference_line.projection"
    )


def test_old_path_first_in_a_fresh_interpreter():
    code = (
        "import trajlab.processing.reconstruction.montanino_punzo as a\n"
        "import trajlab.processing._steps.kinematics as b\n"
        "import trajlab.processing.kinematics.montanino_punzo as c\n"
        "import trajlab.processing.kinematics._step as d\n"
        "assert a is c and b is d, 'two copies'\n"
        "assert c.__name__ == 'trajlab.processing.kinematics.montanino_punzo', c.__name__\n"
        "assert c.__spec__.name == c.__name__, c.__spec__.name\n"
    )
    src = str(Path(trajlab.processing.__file__).resolve().parents[2])  # the trajlab under test
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_the_finder_is_not_public():
    assert "_legacy_paths" not in trajlab.processing.__all__
