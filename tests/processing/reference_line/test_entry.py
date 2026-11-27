# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The entry function of step 01 runs without a configuration."""

import pytest

from trajlab.processing.reference_line import project_to_reference_line


def test_project_to_reference_line_without_config(synthetic):
    out = project_to_reference_line(synthetic.gdf, synthetic.ref_line)
    assert {"pos_lon", "pos_lat", "pos_lon_ref", "ref_line_reversed"} <= set(out.columns)
    assert out["pos_lon"].between(1.0, synthetic.ref_line.length - 1.0, inclusive="neither").all()
    assert out["id"].nunique() == synthetic.gdf["id"].nunique()


def test_project_to_reference_line_names_a_missing_column(synthetic):
    with pytest.raises(ValueError, match="project_to_reference_line requires column `geometry`"):
        project_to_reference_line(synthetic.gdf.drop(columns="geometry").copy(), synthetic.ref_line)
