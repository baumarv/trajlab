# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Stitching evaluation against a hand-labeled ground truth on the older,
more heavily fragmented 2022-11-17 A39 dataset.

The data lives on a network share and is not distributed with this repo.
Point the environment variable ``TRAJLAB_A39_DIR`` at the A39 directory; the tests
are skipped when it is unset. Without the local caches below the first run
reads from the network share for minutes, so the test is also marked
``slow``::

    export TRAJLAB_A39_DIR=/path/to/Trajektorien/A39
    pytest -m external_data tests/processing/stitching/test_stitching_a39_ground_truth.py

Ground truth (needs ``openpyxl``, ``pip install trajlab[external]``):
    $TRAJLAB_A39_DIR/stitching/ground_truth.xlsx
        16 rows, each listing the (unordered, occasionally duplicated) raw
        track ids that a human annotator identified as belonging to one
        real vehicle. Chain lengths range from 2 to 31 fragments.

Raw data ($TRAJLAB_A39_DIR/2022-11-17_v02.csv, ~56 GB for the full day): we extract
only the ~6.3-minute window spanning all ground-truth ids (found via a
byte-offset binary search on the sorted `ts` column, not a full scan), which
also captures all ~1730 other real vehicles present in that window as
genuine background-traffic false-positive material -- same principle as the
synthetic-fragmentation harness, but with real human-verified ground truth
instead of synthetically injected gaps.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
from shapely.geometry import Point

import trajlab
from trajlab import env as tl_env
from trajlab.processing.stitching.cascade import StitchingStage, stitch_trajectories, cascaded_stitching
from tests.conftest import run_pipeline_quietly

A39_ENV_VAR = "TRAJLAB_A39_DIR"
GT_RELPATH = Path("stitching") / "ground_truth.xlsx"
RAW_CSV_RELPATH = Path("2022-11-17_v02.csv")
CACHE_DIR = Path(__file__).resolve().parents[2]  # tests/ (the cache files are listed in .gitignore)
WINDOW_CACHE = CACHE_DIR / "_a39_gt_window_raw.parquet"
PAD_S = 60.0  # seconds of margin around the ground-truth id timespan


def a39_paths() -> tuple:
    """Returns ``(ground_truth_xlsx, raw_csv)``, or skips the calling test.

    Skips when ``TRAJLAB_A39_DIR`` is unset or ``openpyxl`` is missing, and fails
    when the variable is set but the files are not there.
    """
    data_dir = tl_env.get(A39_ENV_VAR)
    if not data_dir:
        pytest.skip(f"{A39_ENV_VAR} is not set")
    pytest.importorskip("openpyxl")
    gt_path = Path(data_dir) / GT_RELPATH
    raw_path = Path(data_dir) / RAW_CSV_RELPATH
    missing = [str(p) for p in (gt_path, raw_path) if not p.exists()]
    if missing:
        pytest.fail(f"{A39_ENV_VAR}={data_dir} lacks: {missing}")
    return gt_path, raw_path


def load_ground_truth_chains() -> list:
    """Returns a list of de-duplicated fragment-id lists, one per real vehicle.

    Each COLUMN in ground_truth.xlsx is one real vehicle; the fragment ids
    belonging to it are listed down that column (NaN-padded to the longest
    chain's length). 31 vehicles x up to 16 fragments each.
    """
    gt_path, _ = a39_paths()
    gt = pd.read_excel(gt_path)
    chains = []
    for col in gt.columns:
        ids = sorted(set(int(v) for v in gt[col].dropna().tolist() if v < 2e15))
        if len(ids) >= 2:
            chains.append(ids)
    return chains


def extract_raw_window(chains: list) -> pd.DataFrame:
    """Extracts the raw CSV rows covering the ground-truth ids' full time
    span (+/- PAD_S seconds) via byte-offset binary search on the
    ts-sorted file, without scanning the 56 GB file end to end."""
    if WINDOW_CACHE.exists():
        return pd.read_parquet(WINDOW_CACHE)

    flat_ids = [i for c in chains for i in c]
    target_start = min(flat_ids) - PAD_S * 1e6
    target_end = max(flat_ids) + PAD_S * 1e6

    _, raw_csv_path = a39_paths()
    size = os.path.getsize(raw_csv_path)

    def read_ts_at(f, pos):
        f.seek(max(pos, 0))
        if pos > 0:
            f.readline()  # discard partial line
        else:
            f.readline()  # skip header
        line = f.readline()
        if not line:
            return None
        try:
            return float(line.split(b",")[0])
        except Exception:
            return None

    with open(raw_csv_path, "rb") as f:
        header_cols = f.readline().decode().strip().split(",")

        lo, hi = 0, size
        while hi - lo > 4096:
            mid = (lo + hi) // 2
            ts = read_ts_at(f, mid)
            if ts is None or ts >= target_start:
                hi = mid
            else:
                lo = mid
        start_off = lo

        lo, hi = 0, size
        while hi - lo > 4096:
            mid = (lo + hi) // 2
            ts = read_ts_at(f, mid)
            if ts is None or ts >= target_end:
                hi = mid
            else:
                lo = mid
        end_off = hi

        f.seek(start_off)
        if start_off > 0:
            f.readline()
        data = f.read(end_off - start_off)

    import io

    df = pd.read_csv(io.BytesIO(data), names=header_cols, header=None)
    df.to_parquet(WINDOW_CACHE)
    return df


def build_processed_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Minimal pipeline pass: projection + alignment + kinematics only
    (lane tracking isn't needed for stitching evaluation)."""
    df_raw = df_raw.copy()
    df_raw["datum"] = pd.to_datetime(df_raw["ts"], unit="us", utc=True)
    geometry = [Point(xy) for xy in zip(df_raw["x"], df_raw["y"])]
    gdf = gpd.GeoDataFrame(df_raw, crs="EPSG:32632", geometry=geometry)
    gdf["orientation"] = gdf["orientation"]

    gdf = gdf[gdf["orientation"] > 0].copy()

    ref_line, _ = trajlab.estimate_ref_lines(gdf)
    config = trajlab.PipelineConfig(
        enable_projection=True,
        enable_alignment=True,
        enable_kinematics=True,
        enable_lanes=False,
        enable_lane_correction=False,
        enable_surroundings=False,
        enable_stitching=False,
        enable_imputation=False,
    )
    return run_pipeline_quietly(gdf, ref_line, config)


def evaluate_against_chains(df_result: pd.DataFrame, df_original_ids: pd.Series, chains: list, all_ids) -> dict:
    """Scores a stitched result against the ground-truth chains.

    Args:
        df_result: Output of stitch_trajectories/cascaded_stitching.
        df_original_ids: The PRE-stitch id for every row in df_result (same
            index), used to map pre-stitch ids to post-stitch final ids.
        chains: Ground-truth fragment-id chains.
        all_ids: All vehicle ids present in the processed dataset (defines
            the "everyone not in a chain is their own true vehicle"
            background set).
    """
    frag_to_final = df_result.groupby(df_original_ids)["id"].first()

    true_vehicle = {}
    for i in all_ids:
        true_vehicle[i] = i
    for chain_idx, chain in enumerate(chains):
        for frag_id in chain:
            true_vehicle[frag_id] = f"chain_{chain_idx}"

    chain_results = []
    for chain_idx, chain in enumerate(chains):
        present = [i for i in chain if i in frag_to_final.index]
        if len(present) < 2:
            continue
        finals = frag_to_final.loc[present]
        n_clusters = finals.nunique()
        largest_cluster_frac = finals.value_counts().iloc[0] / len(finals)
        chain_results.append(
            {
                "chain_idx": chain_idx,
                "n_fragments": len(present),
                "n_final_clusters": n_clusters,
                "fully_reconnected": n_clusters == 1,
                "largest_cluster_frac": largest_cluster_frac,
            }
        )

    groups = pd.DataFrame({"frag_id": frag_to_final.index, "final_id": frag_to_final.values})
    groups["true_vehicle"] = groups["frag_id"].map(true_vehicle)
    false_positive_merges = 0
    for _, sub in groups.groupby("final_id"):
        n_true = sub["true_vehicle"].nunique()
        if n_true > 1:
            false_positive_merges += n_true - 1

    df_chains = pd.DataFrame(chain_results)
    return {
        "n_chains_evaluated": len(df_chains),
        "n_fully_reconnected": int(df_chains["fully_reconnected"].sum()) if not df_chains.empty else 0,
        "mean_largest_cluster_frac": df_chains["largest_cluster_frac"].mean() if not df_chains.empty else np.nan,
        "false_positive_merges": false_positive_merges,
        "per_chain": df_chains,
    }


def pairwise_scores(df_result: pd.DataFrame, df_original_ids: pd.Series, chains: list) -> dict:
    """Pair-counting precision/recall (Rand-index style), more graduated
    than the binary "fully reconnected" metric for ranking many parameter
    combinations: for every pair of fragments that truly belong to the same
    ground-truth chain, did they end up under the same final id (TP) or not
    (FN)? For every pair of fragments from *different* true vehicles that
    ended up merged, that's an FP.
    """
    from itertools import combinations

    frag_to_final = df_result.groupby(df_original_ids)["id"].first()

    total_possible_tp = 0
    true_positives = 0
    for chain in chains:
        present = [i for i in chain if i in frag_to_final.index]
        if len(present) < 2:
            continue
        total_possible_tp += len(present) * (len(present) - 1) // 2
        finals = frag_to_final.loc[present]
        for a, b in combinations(finals.values, 2):
            if a == b:
                true_positives += 1

    chain_of = {}
    for chain_idx, chain in enumerate(chains):
        for frag_id in chain:
            chain_of[frag_id] = chain_idx

    # For each final (post-stitch) group, count cross-true-vehicle pairs as
    # false positives.
    false_positives = 0
    grp_df = pd.DataFrame({"frag_id": frag_to_final.index, "final_id": frag_to_final.values})
    # Fragments not in any labeled chain are each their own singleton true
    # vehicle -- give them a unique sentinel so any merge involving them is
    # always counted as cross-vehicle (never accidentally "equal").
    grp_df["chain"] = [chain_of.get(fid, f"__bg_{fid}") for fid in grp_df["frag_id"]]
    for _, sub in grp_df.groupby("final_id"):
        if len(sub) < 2:
            continue
        for a, b in combinations(sub["chain"].values, 2):
            if a != b:
                false_positives += 1

    recall = true_positives / total_possible_tp if total_possible_tp else np.nan
    precision = (
        true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else np.nan
    )
    beta = 0.5
    f_score = (
        (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
        if precision and recall and (precision + recall) > 0
        else 0.0
    )
    return {
        "recall": recall,
        "precision": precision,
        "f0.5": f_score,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "total_possible_tp": total_possible_tp,
    }


PROCESSED_CACHE = CACHE_DIR / "_a39_gt_processed_cache.parquet"


def get_processed_dataset(chains: list) -> pd.DataFrame:
    """Loads the projected+aligned+kinematics dataset, cached to disk so
    repeated stitching-parameter evaluations (grid search) don't re-run the
    (comparatively slow) projection/alignment/kinematics steps each time."""
    if PROCESSED_CACHE.exists():
        return pd.read_parquet(PROCESSED_CACHE)
    df_raw = extract_raw_window(chains)
    df_processed = build_processed_dataset(df_raw)
    df_processed.drop(columns=["geometry"], errors="ignore").to_parquet(PROCESSED_CACHE)
    return df_processed


@pytest.mark.external_data
@pytest.mark.slow
def test_a39_stitching_against_ground_truth():
    """Scores single-stage and cascaded stitching against the labelled A39 chains."""
    chains = load_ground_truth_chains()
    print(
        f"Loaded {len(chains)} ground-truth chains, "
        f"{sum(len(c) for c in chains)} total fragments (lengths: {sorted(len(c) for c in chains)})."
    )

    print("Loading processed dataset (cached after first run)...")
    df_processed = get_processed_dataset(chains)
    print(
        f"Processed: {len(df_processed)} points, {df_processed['id'].nunique()} vehicles "
        f"(positive-orientation direction only)."
    )

    all_ids = df_processed["id"].unique()
    original_ids_series = df_processed["id"].copy()

    print("\n--- Baseline (no stitching) ---")
    baseline_chains = []
    for chain in chains:
        present = [i for i in chain if i in all_ids]
        if len(present) >= 2:
            baseline_chains.append(len(present))
    print(f"Chains with >=2 fragments present in this direction/window: {len(baseline_chains)}")

    print("\n--- Tuned single-stage (max_gap_sec=16, base_x_error_m=1.0, max_decel_x=3.5, max_len_error_m=0.2) ---")
    df_tuned = stitch_trajectories(
        df_processed, StitchingStage(max_gap_sec=16.0, base_x_error_m=1.0, max_decel_x=3.5, max_len_error_m=0.2)
    )
    result_tuned = evaluate_against_chains(df_tuned, original_ids_series, chains, all_ids)
    print({k: v for k, v in result_tuned.items() if k != "per_chain"})

    print("\n--- Original 4-stage cascade (shipped default) ---")
    df_cascade = cascaded_stitching(df_processed, id_col="id")
    result_cascade = evaluate_against_chains(df_cascade, original_ids_series, chains, all_ids)
    print({k: v for k, v in result_cascade.items() if k != "per_chain"})

    print("\n=== Per-chain comparison ===")
    comp = result_tuned["per_chain"][["chain_idx", "n_fragments", "n_final_clusters", "largest_cluster_frac"]].rename(
        columns={"n_final_clusters": "tuned_clusters", "largest_cluster_frac": "tuned_frac"}
    )
    comp = comp.merge(
        result_cascade["per_chain"][["chain_idx", "n_final_clusters", "largest_cluster_frac"]].rename(
            columns={"n_final_clusters": "cascade_clusters", "largest_cluster_frac": "cascade_frac"}
        ),
        on="chain_idx",
    )
    print(comp.to_string(index=False))

    assert result_cascade["n_chains_evaluated"] > 0
