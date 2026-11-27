# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""T11: results must not depend on the digitising direction of the reference line (B17).

``pos_lon`` has to increase in the direction of travel and ``pos_lat > 0``
has to be left of it, whichever way the reference line was drawn. A reversed
line (e.g. an OSM centreline shared by both directions) must therefore give
the same lanes, neighbours and lane changes as a line drawn in the direction
of travel.
"""

import pandas as pd
import pytest
from shapely.geometry import LineString

import trajlab
from tests.conftest import run_pipeline_quietly

NEIGHBOUR_COLS = [f"id_{p}" for p in ("front_left", "rear_left", "front_right", "rear_right")]


def reversed_line(line: LineString) -> LineString:
    """Returns ``line`` digitised in the opposite direction."""
    return LineString(list(line.coords)[::-1])


def assert_direction_invariant(out_fwd: pd.DataFrame, out_rev: pd.DataFrame) -> None:
    """Checks that two pipeline outputs agree on lanes, neighbours, lane changes and pos_lat."""
    cols = ["id", "datum", "lane", "pos_lat"] + NEIGHBOUR_COLS
    merged = pd.DataFrame(out_fwd[cols]).merge(
        pd.DataFrame(out_rev[cols]), on=["id", "datum"], suffixes=("_fwd", "_rev"), how="outer", indicator=True
    )
    unmatched = int((merged["_merge"] != "both").sum())
    assert unmatched == 0, f"{unmatched} rows exist in only one of the two outputs"

    report = {}
    for col in ["lane"] + NEIGHBOUR_COLS:
        a, b = merged[f"{col}_fwd"], merged[f"{col}_rev"]
        same = (a == b) | (a.isna() & b.isna())
        report[col] = float(same.mean())
    lat_err = float((merged["pos_lat_fwd"] - merged["pos_lat_rev"]).abs().max())
    assert all(v == 1.0 for v in report.values()) and lat_err <= 0.05, (
        f"share of identical values: {report}; max |pos_lat difference| = {lat_err:.3f} m"
    )

    key = ["id", "lc_direction", "lane_start", "lane_end"]
    lc_fwd = trajlab.detect_lane_changes(out_fwd)
    lc_rev = trajlab.detect_lane_changes(out_rev)
    rows_fwd = sorted(map(tuple, lc_fwd[key].to_numpy().tolist())) if len(lc_fwd) else []
    rows_rev = sorted(map(tuple, lc_rev[key].to_numpy().tolist())) if len(lc_rev) else []
    assert rows_fwd == rows_rev, f"lane changes differ:\nforward:  {rows_fwd}\nreversed: {rows_rev}"


def test_t11a_synthetic_reversed_reference_line(synthetic, synthetic_out):
    """The synthetic scenario gives the same result with a reversed reference line."""
    out_rev = run_pipeline_quietly(synthetic.gdf, reversed_line(synthetic.ref_line))
    assert_direction_invariant(synthetic_out, out_rev)


def test_t11b_example_east_reversed_reference_line(example_raw, example_ref_lines, example_default_outputs):
    """The eastbound direction of the synthetic example gives the same result with a reversed reference line."""
    east = example_raw[example_raw["orientation"] > 0]
    out_rev = run_pipeline_quietly(east, reversed_line(example_ref_lines[0]))
    assert_direction_invariant(example_default_outputs["east"], out_rev)


def test_t11c_mixed_directions_raise(example_raw, example_ref_lines):
    """Vehicles travelling in both directions in one call raise a ValueError."""
    with pytest.raises(ValueError, match="(?i)split"):
        trajlab.project_onto_centerline(example_raw, example_ref_lines[0])
