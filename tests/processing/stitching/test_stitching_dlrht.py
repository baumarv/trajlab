# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Stitching test against the DLR Highway Traffic dataset (A39, dlr_ht).

Unlike the synthetic example (generated in the tests), the
DLR dataset is large and not distributed with this package. This test reads
directly from two consecutive raw 5-minute CSV batches in the directory named
by the environment variable ``TRAJLAB_DLRHT_DIR`` and is skipped if the variable
is unset -- it is meant to be run locally by anyone who has the dataset, not
in CI. It takes several minutes, so it is also marked ``slow``::

    export TRAJLAB_DLRHT_DIR=/path/to/dlr_trajectories
    pytest -m external_data tests/processing/stitching/test_stitching_dlrht.py

The DLR raw export assigns each tracked object a persistent numeric "id"
that is *not* reset per 5-minute file, so a vehicle that is continuously
tracked across a file boundary keeps the same id. Trajectories that stop
and reappear under a different id therefore reflect genuine tracking
fragmentation (e.g. occlusion), which is exactly what
`trajlab.processing.stitching.stitch_trajectories` is meant to
repair. This test compares the same two files processed with
`enable_stitching=False` (baseline) vs. `enable_stitching=True` and reports
how much fragmentation gets resolved.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

import trajlab
from trajlab import env as tl_env
from tests.conftest import run_pipeline_quietly

DLRHT_ENV_VAR = "TRAJLAB_DLRHT_DIR"
DLRHT_FILES = [
    "trajectories_241007-130000_241007-130500.csv",
    "trajectories_241007-130500_241007-131000.csv",
]
VEHICLE_CLASSES = ["car", "van", "truck", "motorbike"]


def dlrht_csv_paths() -> list:
    """Returns the DLR-HT batch files, or skips the calling test.

    Skips when ``TRAJLAB_DLRHT_DIR`` is unset, and fails when it is set but the
    expected files are missing, so that a misconfiguration does not pass
    silently.

    Returns:
        List of the two CSV paths in ``DLRHT_FILES`` order.
    """
    data_dir = tl_env.get(DLRHT_ENV_VAR)
    if not data_dir:
        pytest.skip(f"{DLRHT_ENV_VAR} is not set")
    paths = [Path(data_dir) / f for f in DLRHT_FILES]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.fail(f"{DLRHT_ENV_VAR}={data_dir} lacks the DLR-HT batches: {missing}")
    return paths


def parse_dlrht_trajectories(csv_paths: list) -> gpd.GeoDataFrame:
    """Parses raw DLR Highway Traffic CSV batches into pipeline input format.

    Mirrors the column mapping of
    an external DLR parser (``parse_dlr_trajectories``),
    but only maps the columns the pipeline actually needs from scratch
    (id, datum, geometry, class, length, orientation) -- speed and
    acceleration are deliberately *not* mapped from the raw
    velocity/acceleration columns, so that `run_pipeline`
    computes them itself via kinematic reconstruction (Step 3), exactly as
    it would for a dataset that doesn't provide them.

    Args:
        csv_paths: Paths to one or more raw DLR trajectory CSV files
            (concatenated in order).

    Returns:
        GeoDataFrame in EPSG:32632 (UTM 32N, the DLR dataset's native CRS)
        with columns ``id``, ``datum``, ``class``, ``length``,
        ``orientation`` (raw yaw, sign indicates direction of travel), and
        ``geometry``.
    """
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)

    class_cols = [c for c in df.columns if c.startswith("classifications_")]
    df["class"] = df[class_cols].idxmax(axis=1).str.replace("classifications_", "")

    geometry = [Point(xy) for xy in zip(df["center_easting"], df["center_northing"])]
    gdf = gpd.GeoDataFrame(df, crs="EPSG:32632", geometry=geometry)

    gdf["datum"] = pd.to_datetime(gdf["timestamp"])
    gdf["length"] = gdf["dimension_length"]
    gdf["orientation"] = gdf["yaw"]

    return gdf[["id", "datum", "class", "length", "orientation", "geometry"]]


def _fragmentation_stats(df: pd.DataFrame, id_col: str = "id") -> dict:
    """Summarizes per-track duration/length as a fragmentation proxy."""
    if df.empty:
        return {"n_tracks": 0, "median_duration_s": np.nan, "median_length_m": np.nan}
    grp = df.groupby(id_col).agg(
        t_start=("datum", "min"),
        t_end=("datum", "max"),
        lon_min=("pos_lon", "min"),
        lon_max=("pos_lon", "max"),
    )
    duration_s = (grp["t_end"] - grp["t_start"]).dt.total_seconds()
    length_m = grp["lon_max"] - grp["lon_min"]
    return {
        "n_tracks": len(grp),
        "median_duration_s": duration_s.median(),
        "median_length_m": length_m.median(),
    }


@pytest.mark.external_data
@pytest.mark.slow
def test_dlrht_stitching_reduces_fragmentation():
    """Stitching two DLR-HT batches does not increase the number of tracks."""
    csv_paths = dlrht_csv_paths()

    gdf_raw = parse_dlrht_trajectories(csv_paths)
    gdf_raw = gdf_raw[gdf_raw["class"].isin(VEHICLE_CLASSES)].copy()
    gdf_north = gdf_raw[gdf_raw["orientation"] > 0].copy()

    boundary = pd.Timestamp("2024-10-07 13:05:00", tz="UTC")
    ids_before = set(gdf_north.loc[gdf_north["datum"] < boundary, "id"].unique())
    ids_after = set(gdf_north.loc[gdf_north["datum"] >= boundary, "id"].unique())
    print(
        f"Raw ids present before the file boundary: {len(ids_before)}, after: {len(ids_after)}, "
        f"already continuous across it (same id both sides): {len(ids_before & ids_after)}."
    )

    ref_line, _ = trajlab.estimate_ref_lines(gdf_north)

    base_config = dict(
        enable_projection=True,
        enable_alignment=True,
        enable_kinematics=True,
        enable_lanes=True,
        enable_lane_correction=True,
        enable_surroundings=False,
        lanes=trajlab.LanesConfig(n_main_lanes=4),
    )

    config_baseline = trajlab.PipelineConfig(enable_stitching=False, enable_imputation=False, **base_config)
    df_baseline = run_pipeline_quietly(gdf_north, ref_line, config_baseline)
    stats_baseline = _fragmentation_stats(df_baseline)

    config_stitched = trajlab.PipelineConfig(enable_stitching=True, enable_imputation=True, **base_config)
    df_stitched = run_pipeline_quietly(gdf_north, ref_line, config_stitched)
    stats_stitched = _fragmentation_stats(df_stitched)

    print("\n=== Fragmentation comparison (northbound, 13:00-13:10) ===")
    print(f"Track count:         baseline={stats_baseline['n_tracks']:>5}   stitched={stats_stitched['n_tracks']:>5}")
    print(
        f"Median duration (s): baseline={stats_baseline['median_duration_s']:.1f}   "
        f"stitched={stats_stitched['median_duration_s']:.1f}"
    )
    print(
        f"Median length (m):   baseline={stats_baseline['median_length_m']:.1f}   "
        f"stitched={stats_stitched['median_length_m']:.1f}"
    )

    assert not df_stitched.empty
    assert stats_stitched["n_tracks"] <= stats_baseline["n_tracks"], (
        "Stitching should merge some fragmented tracks, not increase the track count."
    )
