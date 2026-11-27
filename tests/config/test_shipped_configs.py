# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Every shipped preset, site file and dataset file loads and passes the configuration checks, without data."""

import pytest

import trajlab
from trajlab import config

#: Keys every dataset file names (docs/readers.md, "Configuration files").
DATASET_KEYS = {"key", "name", "reader", "frame_rate_hz", "lane_source"}


@pytest.mark.parametrize("name", config.list_presets())
def test_every_preset_builds_a_configuration(name):
    assert isinstance(trajlab.load_preset(name), trajlab.PipelineConfig)


@pytest.mark.parametrize("name", config.list_sites())
def test_every_site_file_merges_into_a_preset(name):
    site = config.load_site(name)
    assert site["name"] == name
    assert site["dataset"].replace("_", "") in {d.replace("_", "") for d in config.list_datasets()}
    assert isinstance(trajlab.load_preset("default", site=config.site_pipeline_config(name)), trajlab.PipelineConfig)


@pytest.mark.parametrize("name", config.list_datasets())
def test_every_dataset_file_names_its_reader(name):
    dataset = config.load_dataset(name)
    assert DATASET_KEYS <= set(dataset)
    assert dataset["key"] == name
    assert dataset["frame_rate_hz"] > 0
