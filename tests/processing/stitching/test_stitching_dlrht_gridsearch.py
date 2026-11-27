# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Parameter search for stitch_trajectories, evaluated by synthetic
fragmentation injection on real DLR-HT (A39) data.

We have no ground truth for which raw DLR track fragments are "really" the
same vehicle, so we can't directly measure precision/recall of the shipped
cascade. Instead this script takes real, genuinely continuous single-id
tracks, cuts a real contiguous chunk of points out of the middle (turning
one track into two fragments with a known, controlled gap), and merges the
two fragments back into the *full*, otherwise untouched dataset -- so real
background traffic (other real vehicles, real spacing, real speeds) is
still present as genuine false-positive material. This keeps everything
about the fragments real (real noise, real class/length, real kinematics)
except for the single fact that we know which fragment pairs belong
together, which is exactly what's needed to score stitching decisions.

Usage: ``TRAJLAB_DLRHT_DIR=/path/to/dlr_trajectories pytest -m "external_data and slow"
tests/processing/stitching/test_stitching_dlrht_gridsearch.py -s`` (loads and preprocesses the raw
DLR CSVs once, then tries many parameter combinations against
`stitch_trajectories` cheaply). Skipped when ``TRAJLAB_DLRHT_DIR`` is unset.
"""

import itertools
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import trajlab
from trajlab.processing.stitching.cascade import StitchingStage, stitch_trajectories
from tests.conftest import run_pipeline_quietly
from tests.processing.stitching.test_stitching_dlrht import dlrht_csv_paths, parse_dlrht_trajectories, VEHICLE_CLASSES

RNG_SEED = 42
N_INJECTED_CUTS = 60
GAP_RANGE_S = (1.0, 12.0)  # covers the shipped cascade's stage range (2/5/8/11 s)
MIN_TRACK_DURATION_S = 20.0  # need enough data left on both sides of the cut
MARGIN_S = 5.0  # keep the cut away from the track's very start/end


def build_base_dataset() -> pd.DataFrame:
    """Loads and lightly preprocesses the DLR-HT fixture (projection +
    alignment + kinematics only -- lane tracking isn't needed for
    stitching and is by far the slowest step, so it's skipped here)."""
    gdf_raw = parse_dlrht_trajectories(dlrht_csv_paths())
    gdf_raw = gdf_raw[gdf_raw["class"].isin(VEHICLE_CLASSES)].copy()
    gdf_north = gdf_raw[gdf_raw["orientation"] > 0].copy()

    ref_line, _ = trajlab.estimate_ref_lines(gdf_north)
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
    return run_pipeline_quietly(gdf_north, ref_line, config)


def inject_synthetic_fragments(
    df: pd.DataFrame,
    n_cuts: int = N_INJECTED_CUTS,
    gap_range: tuple = GAP_RANGE_S,
    min_track_duration_s: float = MIN_TRACK_DURATION_S,
    margin_s: float = MARGIN_S,
    id_col: str = "id",
    time_col: str = "datum",
    rng: random.Random = None,
) -> tuple:
    """Cuts real gaps into real tracks, returns (fragmented_df, ground_truth).

    ``ground_truth`` is a list of ``(frag_a_id, frag_b_id, gap_s)`` tuples --
    the pairs that a correct stitching implementation must reconnect.
    Vehicles not selected for cutting keep their original id unchanged, so
    they act as the "background traffic" false-positive material.
    """
    rng = rng or random.Random(RNG_SEED)
    df = df.sort_values([id_col, time_col]).reset_index(drop=True)

    durations = df.groupby(id_col)[time_col].agg(["min", "max"])
    durations["duration_s"] = (durations["max"] - durations["min"]).dt.total_seconds()
    candidates = durations[durations["duration_s"] >= min_track_duration_s].index.tolist()
    rng.shuffle(candidates)
    candidates = candidates[:n_cuts]

    pieces = []
    ground_truth = []
    cut_ids = set(candidates)

    for k, veh_id in enumerate(candidates):
        grp = df[df[id_col] == veh_id].sort_values(time_col).reset_index(drop=True)
        t0, t1 = grp[time_col].iloc[0], grp[time_col].iloc[-1]
        duration_s = (t1 - t0).total_seconds()

        gap_s = rng.uniform(*gap_range)
        # cut point must leave >= margin_s of data before it and
        # >= margin_s + gap_s of data after the gap
        low = margin_s
        high = duration_s - margin_s - gap_s
        if high <= low:
            continue
        cut_offset_s = rng.uniform(low, high)
        cut_t = t0 + pd.Timedelta(seconds=cut_offset_s)
        gap_end_t = cut_t + pd.Timedelta(seconds=gap_s)

        frag_a = grp[grp[time_col] <= cut_t].copy()
        frag_b = grp[grp[time_col] > gap_end_t].copy()
        if frag_a.empty or frag_b.empty:
            continue

        id_a, id_b = f"{veh_id}__cutA{k}", f"{veh_id}__cutB{k}"
        frag_a[id_col] = id_a
        frag_b[id_col] = id_b
        pieces.append(frag_a)
        pieces.append(frag_b)
        ground_truth.append((id_a, id_b, gap_s))

    unaffected = df[~df[id_col].isin(cut_ids)]
    df_fragmented = pd.concat([unaffected] + pieces, ignore_index=True)
    return df_fragmented, ground_truth


def evaluate_params(
    df_fragmented: pd.DataFrame,
    ground_truth: list,
    original_ids: dict,
    **stitch_kwargs,
) -> dict:
    """Runs stitch_trajectories with the given params and scores the result.

    Args:
        df_fragmented: Output of ``inject_synthetic_fragments``.
        ground_truth: Output of ``inject_synthetic_fragments``.
        original_ids: Maps every id in ``df_fragmented`` to the "true
            vehicle" it belongs to (cut fragments both map to the same
            pre-cut id; untouched vehicles map to themselves). Used to
            detect false-positive merges between genuinely different
            vehicles.
        **stitch_kwargs: Forwarded to ``stitch_trajectories``.

    Returns:
        Dict with ``recall``, ``false_positive_pairs``, ``precision``,
        ``f0.5`` (precision-weighted F-score) and ``n_pairs``.
    """
    df_result = stitch_trajectories(df_fragmented, StitchingStage(**stitch_kwargs), id_col="id")

    # Map each PRE-stitch fragment id to its POST-stitch final id (aligned
    # by the shared pandas index, which stitch_trajectories preserves even
    # though it reorders rows).
    frag_to_final = df_result.groupby(df_fragmented["id"])["id"].first()

    true_positives = 0
    for id_a, id_b, _gap in ground_truth:
        if frag_to_final.get(id_a) == frag_to_final.get(id_b):
            true_positives += 1
    recall = true_positives / len(ground_truth) if ground_truth else np.nan

    # False positives: any final group (connected component) that contains
    # fragments belonging to more than one distinct true vehicle.
    groups = pd.DataFrame(
        {
            "frag_id": frag_to_final.index,
            "final_id": frag_to_final.values,
        }
    )
    groups["true_vehicle"] = groups["frag_id"].map(original_ids)
    false_positive_pairs = 0
    for _, sub in groups.groupby("final_id"):
        n_true_vehicles = sub["true_vehicle"].nunique()
        if n_true_vehicles > 1:
            # count each excess wrong vehicle merged into this group
            false_positive_pairs += n_true_vehicles - 1

    precision = (
        true_positives / (true_positives + false_positive_pairs)
        if (true_positives + false_positive_pairs) > 0
        else np.nan
    )
    beta = 0.5  # precision weighted higher: false positives are worse than missed reconnections
    if precision and recall and (precision + recall) > 0:
        f_score = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
    else:
        f_score = 0.0

    return {
        "recall": recall,
        "true_positives": true_positives,
        "false_positive_pairs": false_positive_pairs,
        "precision": precision,
        "f0.5": f_score,
        "n_pairs": len(ground_truth),
    }


@pytest.mark.external_data
@pytest.mark.slow
def test_dlrht_stitching_grid_search():
    """Scores a parameter grid for stitch_trajectories on injected DLR-HT gaps."""
    dlrht_csv_paths()  # skip unless TRAJLAB_DLRHT_DIR is set, even if a cache exists

    cache_path = Path(__file__).resolve().parents[2] / "_dlrht_base_dataset_cache.parquet"
    if cache_path.exists():
        print(f"Loading cached base dataset from {cache_path}...")
        df_base = pd.read_parquet(cache_path)
    else:
        df_base = build_base_dataset()
        df_base.drop(columns=["geometry"], errors="ignore").to_parquet(cache_path)
        print(f"Cached base dataset to {cache_path} for future runs.")

    print(f"Base dataset: {len(df_base)} points, {df_base['id'].nunique()} vehicles.")

    df_fragmented, ground_truth = inject_synthetic_fragments(df_base)
    print(f"Injected {len(ground_truth)} synthetic gaps (out of {N_INJECTED_CUTS} attempted).")

    original_ids = {}
    for veh_id in df_base["id"].unique():
        original_ids[veh_id] = veh_id
    for id_a, id_b, _ in ground_truth:
        true_id = id_a.split("__cutA")[0]
        original_ids[id_a] = true_id
        original_ids[id_b] = true_id

    # Round 2: max_search_distance_m=150 was confirmed strictly harmful in
    # round 1 (halves recall, no precision gain) -- dropped. max_len_error_m
    # narrowed to the region that won round 1. max_gap_sec widened past its
    # round-1 ceiling (12.0 was still the best value tested) to check
    # whether recall keeps improving or precision eventually breaks down.
    # len_weight/speed_weight re-tested now that dl/dv are normalized to a
    # comparable scale to dx_pred (previously numerically inert).
    param_grid = {
        "max_gap_sec": [6.0, 12.0, 16.0, 20.0, 25.0],
        "base_x_error_m": [1.0, 2.0],
        "max_decel_x": [3.5, 6.0],
        "max_len_error_m": [0.2, 0.3, 0.5],
        "len_weight": [0.0, 1.0, 2.0],
        "speed_weight": [0.0, 1.0, 2.0],
    }
    keys = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    print(f"Grid size: {len(combos)} combinations.")

    results = []
    for combo in combos:
        params = dict(zip(keys, combo))
        scores = evaluate_params(df_fragmented, ground_truth, original_ids, **params)
        results.append({**params, **scores})

    df_results = pd.DataFrame(results).sort_values("f0.5", ascending=False)
    out_path = Path(__file__).resolve().parents[2] / "stitching_grid_search_results.csv"
    df_results.to_csv(out_path, index=False)

    print("\nTop 10 parameter combinations by F0.5 (precision-weighted):")
    print(df_results.head(10).to_string(index=False))
    print(f"\nFull results saved to: {out_path}")

    best = df_results.iloc[0].to_dict()
    best_stage = {k: best[k] for k in keys}
    print(f"\nBest single-stage params: {best_stage}")

    # Build a 2-stage cascade from the search: a tight, high-precision
    # first pass (small gap tolerance, tight length gate) followed by the
    # best-found looser pass for longer gaps. Evaluated the same way as any
    # single stage, but via cascaded_stitching so both stages run in
    # sequence on the same fragmented dataset.
    from trajlab.processing.stitching.cascade import cascaded_stitching

    tight_stage = dict(best_stage)
    tight_stage["max_gap_sec"] = min(4.0, best_stage["max_gap_sec"])
    tight_stage["max_len_error_m"] = min(0.2, best_stage["max_len_error_m"])
    candidate_stages = [tight_stage, best_stage]

    def evaluate_cascade(stages, **_ignored):
        df_result = cascaded_stitching(df_fragmented, id_col="id", stages=stages)
        frag_to_final = df_result.groupby(df_fragmented["id"])["id"].first()
        tp_count = sum(1 for a, b, _ in ground_truth if frag_to_final.get(a) == frag_to_final.get(b))
        recall = tp_count / len(ground_truth) if ground_truth else np.nan
        groups = pd.DataFrame({"frag_id": frag_to_final.index, "final_id": frag_to_final.values})
        groups["true_vehicle"] = groups["frag_id"].map(original_ids)
        fp = sum(max(sub["true_vehicle"].nunique() - 1, 0) for _, sub in groups.groupby("final_id"))
        precision = tp_count / (tp_count + fp) if (tp_count + fp) > 0 else np.nan
        beta = 0.5
        f_score = (
            (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
            if precision and recall and (precision + recall) > 0
            else 0.0
        )
        return {
            "recall": recall,
            "true_positives": tp_count,
            "false_positive_pairs": fp,
            "precision": precision,
            "f0.5": f_score,
        }

    cascade_result = evaluate_cascade(candidate_stages)
    print(f"\n2-stage cascade (tight={tight_stage}, loose=best_stage) result: {cascade_result}")
    print(
        f"vs. best single stage: recall={best['recall']:.3f} precision={best['precision']:.3f} f0.5={best['f0.5']:.3f}"
    )

    assert not df_results.empty
    assert len(ground_truth) > 0
