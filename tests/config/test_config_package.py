# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Configuration package: presets, site and dataset files as package data.

The resolved paper presets are pinned against snapshots taken before the library defaults changed in 1.0: a change of
a library default must not change a paper chain.
"""

import json
from pathlib import Path

import pytest

import trajlab
from trajlab import config

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "presets_resolved"


@pytest.mark.parametrize("name", ["ant2027", "drone_hgv_paper"])
def test_paper_presets_resolve_to_their_snapshot(name):
    snapshot = json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))
    resolved = json.loads(json.dumps(trajlab.load_preset(name).to_dict(), sort_keys=True, default=str))
    assert resolved == snapshot


def test_presets_sites_datasets_are_package_data():
    assert {"ant2027", "default", "drone_hgv_paper", "drone_topdown", "roadside_camera"} <= set(config.list_presets())
    assert {"a43", "interaction_zs", "ute"} <= set(config.list_sites())
    assert {"highd", "exid", "ngsim", "interaction", "a43"} <= set(config.list_datasets())


def test_speed_limits_are_the_paper_values_bit_for_bit():
    # values written as the reproduction code of the papers wrote them
    expected = {"exid": 130 / 3.6, "interaction": 120 / 3.6, "ngsim": 65 * 0.44704, "a43": 120 / 3.6,
                "ute": 130 / 3.6, "automatum": 130 / 3.6, "mona": 100 / 3.6}  # fmt: skip
    assert {k: config.speed_limit_mps(k) for k in expected} == expected


def test_old_import_paths_are_aliases():
    from trajlab.config import loader as presets
    from trajlab.config import schema as schema
    from trajlab.config import loader as sites

    assert presets is config.loader and sites is config.loader and schema is config.schema
