# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Stitching parameter search evaluated directly against the real,
hand-labeled A39 ground truth (31 vehicles, 244 fragments) instead of the
synthetic-fragmentation benchmark, which turned out not to transfer well
(see tests/processing/stitching/test_stitching_a39_ground_truth.py -- the synthetic-tuned
single-stage reconnected 0/24 real chains vs. 10/24 for the shipped
4-stage cascade).

Uses the cached processed dataset from test_stitching_a39_ground_truth so
each grid point only re-runs the cheap stitching step, not the
projection/alignment/kinematics preprocessing. Skipped unless ``TRAJLAB_A39_DIR``
is set; run with ``pytest -m "external_data and slow"``.
"""

import itertools
from pathlib import Path

import pandas as pd
import pytest

from trajlab.processing.stitching.cascade import StitchingStage, stitch_trajectories
from tests.processing.stitching.test_stitching_a39_ground_truth import (
    a39_paths,
    load_ground_truth_chains,
    get_processed_dataset,
    pairwise_scores,
)


@pytest.mark.external_data
@pytest.mark.slow
def test_a39_stitching_grid_search():
    """Scores a parameter grid for stitch_trajectories against the A39 ground truth."""
    a39_paths()  # skip unless TRAJLAB_A39_DIR is set, even if a cache exists
    chains = load_ground_truth_chains()
    print(f"Loaded {len(chains)} ground-truth chains, {sum(len(c) for c in chains)} fragments.")

    df_processed = get_processed_dataset(chains)
    print(f"Processed dataset: {len(df_processed)} points, {df_processed['id'].nunique()} vehicles.")
    original_ids = df_processed["id"].copy()

    # Wide net: the earlier synthetic-benchmark winner (16s / 0.2m) badly
    # under-reconnected real chains, and the old cascade's loosest stage
    # (max_gap_sec=11, max_len_error_m=3.0) did much better -- so this grid
    # leans looser/wider than the synthetic-tuned search.
    param_grid = {
        "max_gap_sec": [6.0, 11.0, 16.0, 25.0, 40.0, 60.0],
        "base_x_error_m": [2.0, 3.0],
        "max_decel_x": [3.5, 6.0],
        "max_len_error_m": [0.5, 1.0, 2.0, 3.0],
        "absolute_max_lateral_m": [5.0],
    }
    keys = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    print(f"Grid size: {len(combos)} combinations.")

    results = []
    for combo in combos:
        params = dict(zip(keys, combo))
        df_result = stitch_trajectories(df_processed, StitchingStage(**params))
        scores = pairwise_scores(df_result, original_ids, chains)
        results.append({**params, **scores})

    df_results = pd.DataFrame(results).sort_values("f0.5", ascending=False)
    out_path = Path(__file__).resolve().parents[2] / "a39_gt_grid_search_results.csv"
    df_results.to_csv(out_path, index=False)

    print("\nTop 10 by F0.5 (precision-weighted, real ground truth):")
    print(df_results.head(10).to_string(index=False))
    print(f"\nFull results: {out_path}")

    print("\nFor reference, shipped 4-stage cascade scored (from prior run):")
    print("recall proxy: 10/24 chains fully reconnected, 163 false-positive merges")

    assert not df_results.empty
