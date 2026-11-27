# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Tests of the nested PipelineConfig and its backward-compatible flat names."""

import json
import warnings

import pandas as pd
import pytest

import trajlab
from trajlab.config import EXTERNALLY_USED_FLAT_NAMES, FLAT_ALIASES
from tests.conftest import AUX_ZONE, run_pipeline_quietly

#: A non-default value for every flat name.
FLAT_VALUES = {
    "enable_projection": False,
    "direction_consistency_min": 0.8,
    "enable_alignment": False,
    "align_km_step": 5.0,
    "align_smoothing_sigma_m": 20.0,
    "align_quantile": 0.1,
    "align_target_offset_m": 1.5,
    "align_edge_freeze_bins": 4,
    "enable_stitching": True,
    "stitching_stages": [{"max_gap_sec": 2.0}],
    "enable_imputation": True,
    "imputation_fps": 25,
    "max_impute_gap_sec": 2.0,
    "enable_kinematics": False,
    "frame_rate": 25.0,
    "smooth_window_sec": 3.0,
    "smooth_window_frames": 61,
    "poly_order": 3,
    "max_reversal_m": 10.0,
    "enable_lanes": False,
    "n_main_lanes": 4,
    "auxiliary_lane_zones": [AUX_ZONE],
    "gmm_lon_step": 25.0,
    "gmm_window_size": 150.0,
    "gmm_max_drift": 1.5,
    "enable_lane_correction": False,
    "lc_lat_speed_threshold_mps": 0.2,
    "lc_median_kernel_sec": 0.2,
    "lc_sewma_halfwidth_sec": 0.4,
    "lc_sewma_alpha": 0.8,
    "lc_min_displacement_m": 1.0,
    "output_rate_hz": 5.0,
    "enable_surroundings": False,
    "default_vehicle_length_m": 5.0,
}

NESTED_EQUIVALENT = trajlab.PipelineConfig(
    projection=trajlab.ProjectionConfig(enabled=False, direction_consistency_min=0.8),
    alignment=trajlab.AlignmentConfig(
        enabled=False, km_step=5.0, smoothing_sigma_m=20.0, quantile=0.1, target_offset_m=1.5, edge_freeze_bins=4
    ),
    stitching=trajlab.StitchingConfig(enabled=True, stages=[{"max_gap_sec": 2.0}]),
    imputation=trajlab.ImputationConfig(enabled=True, fps=25, max_gap_sec=2.0),
    kinematics=trajlab.KinematicsConfig(
        enabled=False,
        frame_rate=25.0,
        smooth_window_sec=3.0,
        smooth_window_frames=61,
        poly_order=3,
        max_reversal_m=10.0,
    ),
    lanes=trajlab.LanesConfig(
        enabled=False,
        n_main_lanes=4,
        auxiliary_lane_zones=[AUX_ZONE],
        lon_step_m=25.0,
        window_size_m=150.0,
        max_drift_m=1.5,
    ),
    lane_change=trajlab.LaneChangeConfig(
        enabled=False,
        lat_speed_threshold_mps=0.2,
        median_kernel_sec=0.2,
        sewma_halfwidth_sec=0.4,
        sewma_alpha=0.8,
        min_displacement_m=1.0,
    ),
    resampling=trajlab.ResamplingConfig(rate_hz=5.0),
    surroundings=trajlab.SurroundingsConfig(enabled=False, default_vehicle_length_m=5.0),
)


def test_every_flat_name_is_covered():
    """The test table covers every flat alias (except the deprecated max_lanes)."""
    assert set(FLAT_VALUES) == set(FLAT_ALIASES) - {"max_lanes"}


def test_flat_constructor_equals_nested():
    """A config built from all old flat names equals its nested equivalent."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        flat = trajlab.PipelineConfig(**FLAT_VALUES)
    assert flat == NESTED_EQUIVALENT


@pytest.mark.parametrize("name", sorted(FLAT_VALUES))
def test_flat_attribute_reads_and_writes_nested(name):
    """config.<flat name> reads and writes the nested field."""
    section, attr = FLAT_ALIASES[name]
    config = trajlab.PipelineConfig()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert getattr(config, name) == getattr(getattr(config, section), attr)
        setattr(config, name, FLAT_VALUES[name])
    assert getattr(getattr(config, section), attr) == FLAT_VALUES[name]


@pytest.mark.parametrize("name", sorted(FLAT_ALIASES))
def test_deprecation_only_for_externally_unused_names(name):
    """Externally used flat names are silent aliases; the others (and max_lanes) warn."""
    value = FLAT_VALUES.get(name, 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trajlab.PipelineConfig(**{name: value})
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    should_warn = name not in EXTERNALLY_USED_FLAT_NAMES
    assert bool(deprecations) == should_warn, [str(w.message) for w in deprecations]


def test_max_lanes_maps_to_n_main_lanes():
    with pytest.warns(DeprecationWarning):
        config = trajlab.PipelineConfig(max_lanes=4)
    assert config.lanes.n_main_lanes == 4


def test_unknown_keyword_raises():
    with pytest.raises(TypeError, match="no_such_field"):
        trajlab.PipelineConfig(no_such_field=1)


def test_smooth_window_seconds_and_override():
    """The window follows the sampling rate unless a frame count is given."""
    config = trajlab.PipelineConfig()
    assert config.kinematics.smooth_window_frames is None
    assert config.get_smooth_window_frames(30.0) == 121
    assert config.get_smooth_window_frames(10.0) == 41
    assert config.get_smooth_window_frames(25.0) == 101
    config.kinematics.smooth_window_frames = 31
    assert config.get_smooth_window_frames(10.0) == 31


def test_dict_and_json_round_trip(tmp_path):
    """to_dict/from_dict and to_json/from_json reproduce the configuration."""
    config = NESTED_EQUIVALENT
    assert trajlab.PipelineConfig.from_dict(config.to_dict()) == config
    json.loads(config.to_json())  # plain JSON
    path = tmp_path / "config.json"
    config.to_json(path)
    assert trajlab.PipelineConfig.from_json(path) == config
    assert trajlab.PipelineConfig.from_json(config.to_json()) == config
    assert trajlab.PipelineConfig.from_dict({}) == trajlab.PipelineConfig()


def test_flat_names_give_identical_output(synthetic):
    """A README-style script with old flat names gives the same output as the nested config."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        flat = trajlab.PipelineConfig(
            enable_stitching=False,
            smooth_window_frames=121,
            poly_order=2,
            max_lanes=3,
            gmm_lon_step=50.0,
            output_rate_hz=10.0,
        )
    nested = trajlab.PipelineConfig()
    out_flat = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, flat)
    out_nested = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, nested)
    pd.testing.assert_frame_equal(pd.DataFrame(out_flat), pd.DataFrame(out_nested))
