# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Shared pytest configuration and fixtures.

Expensive inputs (the synthetic two-direction example, its reference lines, the default
pipeline output and the synthetic scenarios) are session-scoped so that each
is computed once per test run. Tests must treat fixture values as read-only
and pass copies to any function that might modify its input.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from typing import TYPE_CHECKING, Any

import pytest

import trajlab
from tests.synthetic import REF_LINE_MARGIN_M, default_scenario

if TYPE_CHECKING:
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import LineString

    from trajlab.io.synthetic import Scenario

#: Extent of the auxiliary lane of ``synthetic_aux`` in road x [m].
AUX_LANE_X = (150.0, 450.0)
#: The auxiliary-lane section in pos_lon metres (the reference line starts
#: REF_LINE_MARGIN_M before the road).
AUX_ZONE = trajlab.AuxLaneZone(AUX_LANE_X[0] + REF_LINE_MARGIN_M, AUX_LANE_X[1] + REF_LINE_MARGIN_M, "acceleration")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--update-golden`` command-line option."""
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Rewrite the golden-master files in tests/golden/ instead of comparing against them.",
    )


@pytest.fixture(scope="session")
def update_golden(request: pytest.FixtureRequest) -> bool:
    """Return whether ``--update-golden`` was passed."""
    return request.config.getoption("--update-golden")


def run_pipeline_quietly(
    gdf: gpd.GeoDataFrame,
    ref_line: LineString | None = None,
    config: trajlab.PipelineConfig | None = None,
    **kwargs: Any,  # Any: keyword arguments of run_pipeline
) -> Any:  # Any: the output frame, or a tuple with events / intermediates as kwargs ask
    """Run ``run_pipeline`` (the processed tracks only) with its console output suppressed.

    The pipeline prints progress messages and changes the global warning
    filters (it ignores all warnings during lane tracking and resets them to
    "default" afterwards). Both are contained here so that they do not leak
    into other tests.

    Args:
        gdf: Raw trajectories.
        ref_line: Reference line.
        config: ``PipelineConfig`` or ``None`` for the defaults.
        **kwargs: Passed to ``run_pipeline``.

    Returns:
        The processed tracks (the old tuple forms when the legacy ``return_events`` / ``return_intermediates`` are
        passed).
    """
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        return trajlab.run_pipeline(gdf, ref_line=ref_line, config=config, **kwargs)


@pytest.fixture(scope="session")
def example_raw() -> gpd.GeoDataFrame:
    """Return the synthetic two-direction example (``trajlab.examples.synthetic_motorway``)."""
    return trajlab.examples.synthetic_motorway()


@pytest.fixture(scope="session")
def example_ref_lines(example_raw: gpd.GeoDataFrame) -> tuple[LineString, LineString]:
    """Return the reference lines ``(east, west)`` extracted from the synthetic example."""
    return trajlab.estimate_ref_lines(example_raw)


@pytest.fixture(scope="session")
def example_default_outputs(
    example_raw: gpd.GeoDataFrame, example_ref_lines: tuple[LineString, LineString]
) -> dict[str, pd.DataFrame]:
    """Return the default pipeline output for both directions of the synthetic example.

    Args:
        example_raw: The synthetic example.
        example_ref_lines: Its reference lines ``(east, west)``.

    Returns:
        Dict with keys ``"east"`` (``orientation > 0``) and ``"west"``
        (``orientation < 0``).
    """
    ref_east, ref_west = example_ref_lines
    return {
        "east": run_pipeline_quietly(example_raw[example_raw["orientation"] > 0], ref_east),
        "west": run_pipeline_quietly(example_raw[example_raw["orientation"] < 0], ref_west),
    }


@pytest.fixture(scope="session")
def synthetic() -> Scenario:
    """Return the standard 3-lane synthetic scenario without noise (two lane changes)."""
    return default_scenario()


@pytest.fixture(scope="session")
def synthetic_out(synthetic: Scenario) -> pd.DataFrame:
    """Return the default pipeline output for ``synthetic``."""
    return run_pipeline_quietly(synthetic.gdf, synthetic.ref_line)


@pytest.fixture(scope="session")
def synthetic_aux() -> Scenario:
    """Return the 3-lane scenario plus an auxiliary lane between x = 150 m and 450 m."""
    return default_scenario(aux_lane_x=AUX_LANE_X)
