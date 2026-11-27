# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Tests of the reproducibility metadata written by run_pipeline and of its reader."""

import json

import pandas as pd
import pytest

import trajlab
from trajlab.metadata import RUN_METADATA_KEY, has_run_metadata, run_metadata
from tests.conftest import run_pipeline_quietly


def test_metadata_sidecar_and_attrs(synthetic, tmp_path):
    """The JSON sidecar and df.attrs hold config, versions, per-step counts and a timestamp."""
    path = tmp_path / "run.json"
    out = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, metadata_path=path)

    meta = json.loads(path.read_text(encoding="utf-8"))
    assert trajlab.run_metadata(out)["config"] == meta["config"]
    assert trajlab.PipelineConfig.from_dict(meta["config"]) == trajlab.PipelineConfig()
    assert meta["library"]["name"] == "trajlab" and meta["library"]["version"]
    assert {"numpy", "pandas", "scipy", "scikit-learn", "shapely", "geopandas"} <= set(meta["dependencies"])
    assert meta["timestamp_utc"].endswith("+00:00")

    steps = {s["step"]: s for s in meta["steps"]}
    assert list(steps) == [s.name for s in trajlab.PIPELINE_STEPS]
    assert steps["stitching"]["status"] == "disabled" and steps["surroundings"]["status"] == "ran"
    assert meta["input"] == {"rows": len(synthetic.gdf), "vehicles": synthetic.gdf["id"].nunique()}
    assert meta["output"] == {"rows": len(out), "vehicles": out["id"].nunique()}
    assert steps["resampling"]["rows_out"] == len(out)


def test_no_metadata_columns(synthetic_out):
    """Metadata never adds columns."""
    assert not any("metadata" in c for c in synthetic_out.columns)
    assert "trajlab" not in synthetic_out.columns


def test_outputs_carry_the_run_metadata_key(synthetic_out):
    """Outputs write the run metadata to ``attrs["trajlab"]``."""
    assert RUN_METADATA_KEY == "trajlab"
    assert run_metadata(synthetic_out) is synthetic_out.attrs["trajlab"]


def test_reader():
    """``run_metadata`` reads ``attrs["trajlab"]`` of an output or of the ``attrs`` mapping itself."""
    meta = {"config": {"which": "new"}}
    out = pd.DataFrame({"id": [1]})
    out.attrs["trajlab"] = meta
    none = pd.DataFrame({"id": [1]})

    assert run_metadata(out) is meta and trajlab.run_metadata(out) is meta
    assert run_metadata(out.attrs) is meta
    assert has_run_metadata(out) and not has_run_metadata(none)
    assert run_metadata(none, {}) == {}
    with pytest.raises(KeyError, match="no run metadata"):
        run_metadata(none)
    with pytest.raises(TypeError):
        run_metadata(42)


def test_reader_after_a_parquet_round_trip(tmp_path):
    """A stored output stays readable (pandas keeps ``attrs`` in parquet)."""
    out = pd.DataFrame({"id": [1, 2], "speed": [80.0, 90.0]})
    out.attrs["trajlab"] = {"config": {"round_decimals": 2}, "perspective": None}
    out.to_parquet(tmp_path / "out.parquet")
    back = pd.read_parquet(tmp_path / "out.parquet")
    assert run_metadata(back) == {"config": {"round_decimals": 2}, "perspective": None}


def test_the_names_before_the_rename_are_gone():
    """``run_trajectory_pipeline`` and the old metadata key were removed before the first public version."""
    assert not hasattr(trajlab, "run_trajectory_pipeline")
    old = pd.DataFrame({"id": [1]})
    old.attrs["trajectory_pipeline"] = {"config": {}}
    assert not has_run_metadata(old)
