# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Behaviour tests that encode the *intended* conventions of the pipeline.

Conventions:

* ``pos_lat > 0`` is left of the direction of travel.
* Lane ``0`` is an auxiliary lane, lane ``1`` the rightmost main lane, IDs
  increase to the left.
* ``*_left`` neighbours are in lane ID + 1, ``*_right`` in lane ID - 1.
* A "left" lane change moves to a higher lane ID and a larger ``pos_lat``.
* The final output is on a common 10 Hz grid; no rows are dropped silently.
* No public function mutates its input.

Tests that the current code fails are marked
``xfail(strict=True, reason="B<n>: ...")``. Bugs B1-B9 come from the code
review; B10 and higher were found while writing these tests. When a fix makes
such a test pass, ``strict=True`` turns the unexpected pass into a failure,
so the marker has to be removed together with the fix.
"""

import contextlib
import copy
import io
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

import trajlab

try:  # archived experimental modules; their convention cases skip without them
    from experimental import car_following, desired_speed
except ImportError:  # pragma: no cover - depends on PYTHONPATH
    car_following = desired_speed = None
_EXPERIMENTAL = pytest.mark.skipif(car_following is None, reason="archived experimental module")
from tests.conftest import AUX_ZONE, run_pipeline_quietly  # noqa: E402
from tests.synthetic import (  # noqa: E402
    ORIGIN,
    REF_LINE_MARGIN_M,
    T0,
    default_scenario,
    frame_times,
    lane_center,
    merge_scenario,
)

GRID_NS = 100_000_000  # 10 Hz
GRID_TOL_NS = 1_000_000  # 1 ms


def _xfail(bug: str, reason: str, **kwargs):
    return pytest.mark.xfail(strict=True, reason=f"{bug}: {reason}", **kwargs)


def _quiet(func):
    """Wraps ``func`` so that its console output and warning-filter changes do not leak."""

    def wrapper(*args, **kwargs):
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            return func(*args, **kwargs)

    return wrapper


def _attach_truth(out: pd.DataFrame, truth_lanes: pd.DataFrame, tol_ms: float = 1.0) -> pd.DataFrame:
    """Joins the true lane and position of each output row (nearest frame within ``tol_ms``)."""
    left = pd.DataFrame(out[["id", "datum", "lane", "pos_lat"]]).sort_values("datum")
    right = truth_lanes.rename(columns={"lane": "true_lane"}).sort_values("datum")
    merged = pd.merge_asof(
        left,
        right[["id", "datum", "true_lane", "x", "y"]],
        on="datum",
        by="id",
        direction="nearest",
        tolerance=pd.Timedelta(milliseconds=tol_ms),
    )
    return merged.dropna(subset=["true_lane"])


def _near_crossover(df: pd.DataFrame, crossovers: pd.DataFrame, margin_s: float = 1.0) -> pd.Series:
    """Marks rows of lane-changing vehicles within ``margin_s`` of their crossover."""
    mask = pd.Series(False, index=df.index)
    for _, c in crossovers.iterrows():
        dt = (df["datum"] - c["datum_cross"]).dt.total_seconds().abs()
        mask |= (df["id"] == c["id"]) & (dt <= margin_s)
    return mask


def _lane_agreement(out, scenario) -> tuple:
    merged = _attach_truth(out, scenario.truth["lanes"])
    merged = merged[~_near_crossover(merged, scenario.truth["crossovers"])]
    share = float((merged["lane"] == merged["true_lane"]).mean())
    table = pd.crosstab(merged["true_lane"], merged["lane"], rownames=["true"], colnames=["pipeline"])
    return share, table


# =============================================================================
# T1: lane IDs
# =============================================================================
def test_t1_main_lane_ids(synthetic, synthetic_out):
    """Rightmost main lane is lane 1, the leftmost of three is lane 3."""
    share, table = _lane_agreement(synthetic_out, synthetic)
    assert share >= 0.99, f"only {share:.1%} of rows carry the true lane ID\n{table}"


def test_t1_aux_lane_ids_without_alignment(synthetic_aux):
    """With alignment disabled, the auxiliary lane is 0 and main lanes are 1..3."""
    config = trajlab.PipelineConfig(lanes=trajlab.LanesConfig(auxiliary_lane_zones=[AUX_ZONE]), enable_alignment=False)
    out = run_pipeline_quietly(synthetic_aux.gdf, synthetic_aux.ref_line, config)
    share, table = _lane_agreement(out, synthetic_aux)
    assert share >= 0.99, f"only {share:.1%} of rows carry the true lane ID\n{table}"


def test_t1_aux_lane_ids_default_alignment(synthetic_aux):
    """With the default alignment, the auxiliary lane is 0 and main lanes are 1..3."""
    config = trajlab.PipelineConfig(lanes=trajlab.LanesConfig(auxiliary_lane_zones=[AUX_ZONE]))
    out = run_pipeline_quietly(synthetic_aux.gdf, synthetic_aux.ref_line, config)
    share, table = _lane_agreement(out, synthetic_aux)
    assert share >= 0.99, f"only {share:.1%} of rows carry the true lane ID\n{table}"


def test_collapse_keeps_unassigned_and_aux_lane():
    """Raw main lanes are numbered by lateral order; -1 and 0 are never remapped."""
    df = pd.DataFrame(
        {
            "lane": [-1, 0, 7, 7, 3, 3],
            "pos_lat": [9.0, -1.8, 2.0, 2.1, 5.7, 5.8],
        }
    )
    out = trajlab.collapse_and_standardize_lanes(df, max_lanes=3)
    assert out["lane"].tolist() == [-1, 0, 1, 1, 2, 2]


def test_aux_lane_only_inside_zones(synthetic_aux):
    """Lane 0 occurs only inside the auxiliary-lane zone."""
    out = run_pipeline_quietly(
        synthetic_aux.gdf,
        synthetic_aux.ref_line,
        trajlab.PipelineConfig(lanes=trajlab.LanesConfig(auxiliary_lane_zones=[AUX_ZONE])),
    )
    aux_rows = out[out["lane"] == trajlab.conventions.AUX_LANE]
    assert len(aux_rows) > 0
    assert AUX_ZONE.contains(aux_rows["pos_lon"]).all()


def test_alignment_ignores_aux_lane_zones(synthetic_aux):
    """On a straight road the alignment is a constant shift, also inside the auxiliary zone (B10).

    The road edge (the 5 % quantile of lane 1 at y = 1.875 m) is moved to
    2.0 m, so every point must end up at its true y + 0.125 m.
    """
    projected = trajlab.project_onto_centerline(synthetic_aux.gdf, synthetic_aux.ref_line)
    aligned, _ = _quiet(trajlab.align_to_lower_bound)(projected, aux_lane_zones=[AUX_ZONE])
    truth = synthetic_aux.truth["lanes"][["id", "datum", "y"]]
    merged = pd.DataFrame(aligned[["id", "datum", "pos_lat"]]).merge(truth, on=["id", "datum"])
    error = (merged["pos_lat"] - (merged["y"] + 0.125)).abs()
    assert error.max() <= 0.1, f"max deviation from a constant shift: {error.max():.2f} m"


def test_alignment_zone_bridging_survives_aux_points_just_outside_the_zone(synthetic_aux):
    """Auxiliary-lane points that spill into the bin before the zone must not tilt the alignment.

    Shifting the auxiliary-lane points 5 m backwards puts some of them into the bin just outside
    the zone; before the fix that bin anchored the interpolation across the zone.
    """
    projected = trajlab.project_onto_centerline(synthetic_aux.gdf, synthetic_aux.ref_line)
    lowest = projected["pos_lat"] < projected["pos_lat"].quantile(0.02) + 1.0
    aux = lowest & AUX_ZONE.contains(projected["pos_lon"])
    spilled = projected.copy()
    spilled.loc[aux, "pos_lon"] -= 5.0
    aligned, _ = _quiet(trajlab.align_to_lower_bound)(spilled, aux_lane_zones=[AUX_ZONE])
    corr = aligned.loc[~aux, "y_correction"]
    assert corr.max() - corr.min() <= 0.15, f"alignment tilted by {corr.max() - corr.min():.2f} m"


# =============================================================================
# T2: neighbours
# =============================================================================
def _neighbour_rows(out: pd.DataFrame, pos: str) -> pd.DataFrame:
    """Joins each row with the row of its ``id_<pos>`` neighbour at the same timestamp."""
    df = pd.DataFrame(out[["id", "datum", "lane", "pos_lat", f"id_{pos}"]]).dropna(subset=[f"id_{pos}"])
    nb = pd.DataFrame(out[["id", "datum", "lane", "pos_lat"]]).rename(
        columns={"id": f"id_{pos}", "lane": "nb_lane", "pos_lat": "nb_pos_lat"}
    )
    df[f"id_{pos}"] = df[f"id_{pos}"].astype(nb[f"id_{pos}"].dtype)
    return df.merge(nb, on=[f"id_{pos}", "datum"], how="inner")


@pytest.mark.parametrize(
    "pos,offset,sign",
    [
        ("front_left", 1, 1),
        ("rear_left", 1, 1),
        ("front_right", -1, -1),
        ("rear_right", -1, -1),
    ],
)
def test_t2_neighbour_side_synthetic(synthetic_out, pos, offset, sign):
    """``*_left`` neighbours are in lane + 1 with larger pos_lat, ``*_right`` in lane - 1 with smaller."""
    pairs = _neighbour_rows(synthetic_out, pos)
    assert len(pairs) > 100
    in_lane = (pairs["nb_lane"] == pairs["lane"] + offset).mean()
    on_side = (np.sign(pairs["nb_pos_lat"] - pairs["pos_lat"]) == sign).mean()
    assert in_lane >= 0.99 and on_side >= 0.99, (
        f"{pos}: {in_lane:.1%} in lane {offset:+d}, {on_side:.1%} on the expected side (n={len(pairs)})"
    )


def test_t2_neighbour_ids_match_truth(synthetic, synthetic_out):
    """All six neighbour IDs match the ground truth away from lane changes."""
    truth = synthetic.truth["neighbours"]
    t_cross = synthetic.truth["crossovers"]["t_cross"].to_numpy()
    truth = truth[np.min(np.abs(truth["t"].to_numpy()[:, None] - t_cross[None, :]), axis=1) > 1.0]
    cols = [f"id_{p}" for p in ("front", "rear", "front_left", "rear_left", "front_right", "rear_right")]
    out = pd.DataFrame(synthetic_out[["id", "datum"] + cols]).sort_values("datum")
    merged = pd.merge_asof(
        truth.sort_values("datum"),
        out,
        on="datum",
        by="id",
        suffixes=("_true", ""),
        direction="nearest",
        tolerance=pd.Timedelta(milliseconds=50),
    ).dropna(subset=["id_front_true"], how="all")
    report = {}
    for col in cols:
        same = (merged[col] == merged[f"{col}_true"]) | (merged[col].isna() & merged[f"{col}_true"].isna())
        report[col] = float(same.mean())
    assert min(report.values()) >= 0.95, f"share of matching neighbour IDs: {report}"


@pytest.mark.parametrize("direction", ["east", "west"])
def test_t2_example_front_left_has_larger_pos_lat(example_default_outputs, direction):
    """On the synthetic example, at least 95 % of ``id_front_left`` neighbours are further left."""
    pairs = _neighbour_rows(example_default_outputs[direction], "front_left")
    assert len(pairs) > 100
    share = float((pairs["nb_pos_lat"] > pairs["pos_lat"]).mean())
    assert share >= 0.95, f"{share:.1%} of id_front_left neighbours have a larger pos_lat (n={len(pairs)})"


# =============================================================================
# T3: lane-change direction and timing
# =============================================================================
def _lane_changes_of(out: pd.DataFrame, vid: int) -> pd.DataFrame:
    lc = trajlab.detect_lane_changes(out)
    assert not lc.empty, "no lane change detected at all"
    return lc[lc["id"] == vid]


def test_t3_left_lane_change_label(synthetic_out):
    """A move from lane 1 to lane 2 (pos_lat increasing) is labelled "left" (+1)."""
    lc = _lane_changes_of(synthetic_out, 1)
    assert len(lc) == 1, lc
    row = lc.iloc[0]
    assert (row["lc_direction"], row["lane_start"], row["lane_end"]) == (1, 1, 2), row.to_dict()


def test_t3_right_lane_change_label(synthetic_out):
    """A move from lane 3 to lane 2 (pos_lat decreasing) is labelled "right" (-1)."""
    lc = _lane_changes_of(synthetic_out, 2)
    assert len(lc) == 1, lc
    row = lc.iloc[0]
    assert (row["lc_direction"], row["lane_start"], row["lane_end"]) == (-1, 3, 2), row.to_dict()


def test_t3_merge_from_aux_lane_is_left_and_visible_as_right_neighbour():
    """A merge from the auxiliary lane is a left change 0 -> 1, and lane-1 vehicles see the merger on their right."""
    sc = merge_scenario()
    out = run_pipeline_quietly(
        sc.gdf, sc.ref_line, trajlab.PipelineConfig(lanes=trajlab.LanesConfig(auxiliary_lane_zones=[AUX_ZONE]))
    )

    lc = _lane_changes_of(out, 3)
    assert len(lc) == 1, lc
    row = lc.iloc[0]
    assert (row["lc_direction"], row["lane_start"], row["lane_end"]) == (1, 0, 1), row.to_dict()

    truth = sc.truth["neighbours"]
    t_cross = sc.truth["crossovers"].set_index("id").loc[3, "t_cross"]
    before = truth[(truth["t"] < t_cross - 1.0) & (truth["lane"] == 1)]
    expected = before[(before["id_front_right"] == 3) | (before["id_rear_right"] == 3)]
    assert len(expected) >= 4, "scenario should place lane-1 vehicles next to the merger"
    merged = expected.merge(
        pd.DataFrame(out[["id", "datum", "id_front_right", "id_rear_right"]]),
        on=["id", "datum"],
        suffixes=("_true", ""),
    )
    assert len(merged) == len(expected)
    for col in ("id_front_right", "id_rear_right"):
        same = (merged[col] == merged[f"{col}_true"]) | (merged[col].isna() & merged[f"{col}_true"].isna())
        assert same.all(), merged[["id", "datum", col, f"{col}_true"]][~same]


@pytest.mark.parametrize("vid", [1, 2])
def test_t3_crossover_timing(synthetic, synthetic_out, vid):
    """The lane in the output switches within +-0.2 s of the true crossover."""
    truth = synthetic.truth["crossovers"].set_index("id").loc[vid]
    veh = synthetic_out[synthetic_out["id"] == vid].sort_values("datum")
    switches = veh.loc[veh["lane"].diff().fillna(0) != 0, "datum"]
    assert len(switches) == 1, f"expected exactly one lane switch, got {len(switches)}"
    error = (switches.iloc[0] - truth["datum_cross"]).total_seconds()
    assert abs(error) <= 0.2, f"crossover detected {error:+.3f} s from the truth"


def _single_lane_change_frame(lane_from: int, lane_to: int, duration: float, total_s: float, fps: float = 30.0):
    """One vehicle with a cosine lane change in the middle of its track, with correct lane IDs."""
    t, datum = frame_times(total_s, fps)
    t_start = total_s / 2.0 - duration / 2.0
    tau = np.clip((t - t_start) / duration, 0.0, 1.0)
    y_from, y_to = lane_center(lane_from), lane_center(lane_to)
    y = y_from + (y_to - y_from) * (1.0 - np.cos(np.pi * tau)) / 2.0
    lane = np.where(np.abs(y - y_from) < np.abs(y - y_to), lane_from, lane_to)
    return pd.DataFrame(
        {
            "id": 1,
            "datum": datum,
            "pos_lon": 25.0 * t,
            "pos_lat": y,
            "lane": lane,
            "speed": 90.0,
            "length": 4.5,
        }
    ), T0 + pd.Timedelta(seconds=total_s / 2.0)


def test_t3_detection_direction_with_correct_lane_ids():
    """The detector labels an increasing pos_lat "left" (+1), independently of the lane tracker."""
    df, _ = _single_lane_change_frame(1, 2, duration=4.0, total_s=20.0)
    lc = trajlab.detect_lane_changes(df)
    assert len(lc) == 1
    assert (lc.iloc[0]["lc_direction"], lc.iloc[0]["lane_start"], lc.iloc[0]["lane_end"]) == (1, 1, 2)


def test_t3_slow_drift_lane_correction():
    """A lane change too slow for the detector is still split at the true crossover.

    The drift takes 100 s, so its lateral speed stays below the SEWMA
    threshold and ``apply_lane_correction`` falls back to its no-manoeuvre
    branch. Two background vehicles provide the lane centres.
    """
    drift, t_cross = _single_lane_change_frame(1, 2, duration=100.0, total_s=120.0)
    t, datum = frame_times(120.0)
    background = [
        pd.DataFrame(
            {
                "id": vid,
                "datum": datum,
                "pos_lon": 30.0 * t + 50.0,
                "pos_lat": lane_center(lane),
                "lane": lane,
                "speed": 108.0,
                "length": 4.5,
            }
        )
        for vid, lane in ((10, 1), (20, 2))
    ]
    df = pd.concat([drift] + background, ignore_index=True)
    corrected, lc, _ = _quiet(trajlab.apply_lane_correction)(df.copy())
    assert lc.empty or 1 not in set(lc["id"]), "the drift should not be detected as a manoeuvre"
    veh = corrected[corrected["id"] == 1].sort_values("datum")
    assert veh["lane_fixed"].iloc[0] == 1 and veh["lane_fixed"].iloc[-1] == 2, (
        f"lane_fixed runs {veh['lane_fixed'].iloc[0]} -> {veh['lane_fixed'].iloc[-1]}"
    )
    switch = veh.loc[veh["lane_fixed"].diff().fillna(0) != 0, "datum"]
    assert len(switch) == 1 and abs((switch.iloc[0] - t_cross).total_seconds()) <= 0.5


# =============================================================================
# T4: no input mutation
# =============================================================================
@pytest.fixture(scope="module")
def small_scenario():
    """A shorter variant of the standard scenario to keep T4 fast."""
    return default_scenario(duration_s=15.0)


@pytest.fixture(scope="module")
def stage_inputs(small_scenario):
    """Inputs for each pipeline stage, produced by the pipeline itself."""
    sc = small_scenario
    off = dict(enable_kinematics=False, enable_lanes=False, enable_lane_correction=False, enable_surroundings=False)
    projected = run_pipeline_quietly(sc.gdf, sc.ref_line, trajlab.PipelineConfig(**off))
    smoothed = run_pipeline_quietly(
        sc.gdf,
        sc.ref_line,
        trajlab.PipelineConfig(enable_lanes=False, enable_lane_correction=False, enable_surroundings=False),
    )
    with_lanes = run_pipeline_quietly(
        sc.gdf, sc.ref_line, trajlab.PipelineConfig(enable_lane_correction=False, enable_surroundings=False)
    )
    corrected = run_pipeline_quietly(sc.gdf, sc.ref_line, trajlab.PipelineConfig(enable_surroundings=False))
    final = run_pipeline_quietly(sc.gdf, sc.ref_line)
    fragmented_lanes = pd.DataFrame(with_lanes).copy()
    fragmented_lanes["lane"] = fragmented_lanes["lane"] + 2  # IDs 2..4 force the KMeans remap
    tz_aware = pd.DataFrame(with_lanes).copy()
    tz_aware["datum"] = tz_aware["datum"].dt.tz_localize("UTC")
    lane_centers = _quiet(trajlab.apply_lane_correction)(pd.DataFrame(with_lanes).copy())[2]
    road = gpd.GeoDataFrame(
        {"nodes": [[1, 2], [2, 3], [3, 4]]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)]), LineString([(2, 0), (3, 0)])],
        crs="EPSG:4326",
    )
    return {
        "raw": sc.gdf,
        "ref_line": sc.ref_line,
        "projected": projected,
        "smoothed": smoothed,
        "with_lanes": pd.DataFrame(with_lanes),
        "fragmented_lanes": fragmented_lanes,
        "tz_aware": tz_aware,
        "corrected": pd.DataFrame(corrected),
        "final": pd.DataFrame(final),
        "lane_centers": lane_centers,
        "road": road,
    }


def _case(name, input_key, call, xfail=None, experimental=False):
    """One T4 case: function ``name`` called on a copy of ``stage_inputs[input_key]``."""
    marks = ([_xfail(*xfail)] if xfail else []) + ([_EXPERIMENTAL] if experimental else [])
    return pytest.param(input_key, call, id=name, marks=marks)


MUTATION_CASES = [
    _case("run_pipeline", "raw", lambda d, s: trajlab.run_pipeline(d, s["ref_line"])),
    _case("project_onto_centerline", "raw", lambda d, s: trajlab.project_onto_centerline(d, s["ref_line"])),
    _case("estimate_ref_lines", "raw", lambda d, s: trajlab.estimate_ref_lines(d)),
    _case("align_to_lower_bound", "projected", lambda d, s: trajlab.align_to_lower_bound(d)),
    _case(
        "estimate_lanes_rolling_tracker",
        "smoothed",
        lambda d, s: trajlab.estimate_lanes_rolling_tracker(d, max_lanes=3),
    ),
    _case(
        "collapse_and_standardize_lanes",
        "fragmented_lanes",
        lambda d, s: trajlab.collapse_and_standardize_lanes(d, max_lanes=3),
    ),
    _case("apply_lane_correction", "with_lanes", lambda d, s: trajlab.apply_lane_correction(d)),
    _case("apply_lane_correction[tz-aware]", "tz_aware", lambda d, s: trajlab.apply_lane_correction(d)),
    _case(
        "resolve_in_lane_conflicts", "corrected", lambda d, s: trajlab.resolve_in_lane_conflicts(d, s["lane_centers"])
    ),
    _case("detect_lane_changes", "final", lambda d, s: trajlab.detect_lane_changes(d)),
    _case("estimate_lane_axis_sign", "final", lambda d, s: trajlab.estimate_lane_axis_sign(d)),
    _case("compute_surroundings", "corrected", lambda d, s: trajlab.compute_surroundings(d)),
    _case("resample_to_output_grid", "corrected", lambda d, s: trajlab.resample_to_output_grid(d, 10.0)),
    _case("stitch_trajectories", "smoothed", lambda d, s: trajlab.stitch_trajectories(d)),
    _case("cascaded_stitching", "smoothed", lambda d, s: trajlab.cascaded_stitching(d)),
    _case("impute_trajectories", "smoothed", lambda d, s: trajlab.impute_trajectories(d, n_cores=1)),
    _case(
        "filter_car_following_periods",
        "final",
        lambda d, s: car_following.filter_car_following_periods(d, min_duration_sec=3.0),
        experimental=True,
    ),
    _case("calculate_cc0", "final", lambda d, s: car_following.calculate_cc0(d), experimental=True),
    _case("calculate_cc8_cc9", "final", lambda d, s: car_following.calculate_cc8_cc9(d), experimental=True),
    _case(
        "calculate_wiedemann_parameters",
        "final",
        lambda d, s: car_following.calculate_wiedemann_parameters(d),
        experimental=True,
    ),
    _case(
        "estimate_desired_speed_hoogendoorn",
        "final",
        lambda d, s: desired_speed.estimate_desired_speed_hoogendoorn(d),
        experimental=True,
    ),
    _case(
        "estimate_desired_speed_freeflow",
        "final",
        lambda d, s: desired_speed.estimate_desired_speed_freeflow(d),
        experimental=True,
    ),
]


@pytest.mark.parametrize("input_key,call", MUTATION_CASES)
def test_t4_no_input_mutation(stage_inputs, input_key, call):
    """The public function leaves the DataFrame passed to it unchanged."""
    frame = stage_inputs[input_key].copy(deep=True)
    before = copy.deepcopy(frame)
    _quiet(call)(frame, stage_inputs)
    pd.testing.assert_frame_equal(frame, before)


def test_t4_kinematic_smoothing_keeps_arrays():
    """``apply_kinematic_smoothing`` does not write into the arrays passed to it."""
    t, datum = frame_times(10.0)
    x = 25.0 * t
    y = np.full_like(t, 1.875)
    x_before, y_before = x.copy(), y.copy()
    trajlab.apply_kinematic_smoothing(x, y, datum.values, smooth_window_frames=121)
    np.testing.assert_array_equal(x, x_before)
    np.testing.assert_array_equal(y, y_before)


def test_t4_pipeline_keeps_global_warning_filters(synthetic):
    """A pipeline run leaves ``warnings.filters`` unchanged (B14)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        before = list(warnings.filters)
        with contextlib.redirect_stdout(io.StringIO()):
            trajlab.run_pipeline(synthetic.gdf, synthetic.ref_line)
        after = list(warnings.filters)
    assert after == before


# =============================================================================
# T5: output grid
# =============================================================================
def test_t5_output_on_common_10hz_grid(synthetic_out):
    """Every output timestamp lies on a common 10 Hz grid (within 1 ms).

    The grid is anchored at whole multiples of 100 ms since the Unix epoch,
    so it is shared by all vehicles and by different recordings.
    """
    ns = pd.DatetimeIndex(synthetic_out["datum"]).asi8
    offset = np.minimum(ns % GRID_NS, GRID_NS - ns % GRID_NS)
    off_grid = float((offset > GRID_TOL_NS).mean())
    assert off_grid == 0.0, f"{off_grid:.1%} of output timestamps are off the 10 Hz grid"


def test_t5_row_count_matches_grid(synthetic, synthetic_out):
    """Each vehicle has one row per 10 Hz grid point inside its observed span.

    The span runs from the vehicle's first to its last raw timestamp; the
    synthetic road is long enough that no point is clamped by Step 1.
    """
    raw = synthetic.gdf
    span = raw.groupby("id")["datum"].agg(["min", "max"])
    first = np.ceil(pd.DatetimeIndex(span["min"]).asi8 / GRID_NS).astype(np.int64)
    last = np.floor(pd.DatetimeIndex(span["max"]).asi8 / GRID_NS).astype(np.int64)
    expected = pd.Series(last - first + 1, index=span.index)
    actual = synthetic_out.groupby("id").size().reindex(expected.index, fill_value=0)
    wrong = actual[actual != expected]
    assert wrong.empty, (
        f"{len(wrong)} of {len(expected)} vehicles have the wrong row count; "
        f"rows total: actual={actual.sum()} expected={expected.sum()}"
    )


def test_t5_no_vehicle_dropped(synthetic, synthetic_out):
    """Every input vehicle appears in the output."""
    assert set(synthetic.gdf["id"]) == set(synthetic_out["id"])


def test_t5_headway_matches_truth(synthetic, synthetic_out):
    """``headway_front`` equals the true centre-to-centre distance within 0.1 m."""
    out = pd.DataFrame(synthetic_out[["id", "datum", "id_front", "headway_front"]]).dropna(subset=["id_front"])
    truth = synthetic.truth["lanes"][["id", "datum", "x"]]
    ego = out.merge(truth, on=["id", "datum"], how="left")
    front = truth.rename(columns={"id": "id_front", "x": "x_front"})
    ego["id_front"] = ego["id_front"].astype(front["id_front"].dtype)
    ego = ego.merge(front, on=["id_front", "datum"], how="left")
    assert ego["x"].notna().all() and ego["x_front"].notna().all()
    error = (ego["headway_front"] - (ego["x_front"] - ego["x"])).abs()
    assert error.max() <= 0.1, (
        f"max |headway error| = {error.max():.3f} m; {(error > 0.1).mean():.1%} of {len(error)} rows exceed 0.1 m"
    )


# =============================================================================
# T6: imputation grid
# =============================================================================
def test_t6_imputation_grid_does_not_drift():
    """Over 60 s at 30 fps, imputed timestamps stay within 1 ms of ``t0 + k/30``."""
    t, datum = frame_times(60.0)
    keep = (t < 20.0) | (t > 21.0)  # a 1 s gap to fill
    df = pd.DataFrame(
        {
            "id": 1,
            "datum": datum[keep],
            "pos_lon": 25.0 * t[keep],
            "pos_lat": 1.875,
            "length": 4.5,
            "class": "Car",
        }
    )
    out = _quiet(trajlab.impute_trajectories)(df, fps=30, n_cores=1)
    # The imputed track is gap-free, so its k-th sample belongs at t0 + k/30.
    # (Rounding each timestamp to the nearest frame would hide the drift,
    # which wraps around every frame.)
    elapsed_ns = (pd.DatetimeIndex(out["datum"]) - T0).asi8
    k = np.arange(len(out))
    error_ms = np.abs(elapsed_ns - k * 1e9 / 30) / 1e6
    assert len(out) == len(t) and error_ms.max() <= 1.0, (
        f"{len(out)} imputed samples for {len(t)} frames; max deviation from t0 + k/30: {error_ms.max():.1f} ms"
    )


def test_t6_imputation_keeps_coordinates(synthetic):
    """With imputation enabled, each row's UTM coordinates still match its Frenet position.

    The road runs along +x from ``ORIGIN``, and the reference line starts
    ``REF_LINE_MARGIN_M`` before it, so ``utm_x = ORIGIN_x - margin + pos_lon``.
    """
    raw = synthetic.gdf.copy()
    raw["utm_x"] = raw.geometry.x
    raw["utm_y"] = raw.geometry.y
    config = trajlab.PipelineConfig(enable_imputation=True)
    out = run_pipeline_quietly(raw, synthetic.ref_line, config)
    expected_x = ORIGIN[0] - REF_LINE_MARGIN_M + out["pos_lon"]
    consistent = ((out["utm_x"] - expected_x).abs() <= 0.5).mean()
    assert consistent >= 0.99, f"only {consistent:.1%} of rows have utm_x within 0.5 m of pos_lon"


def test_t6_imputation_flags_and_gap_limit():
    """Filled grid points are flagged; gaps longer than max_gap_sec stay gaps."""
    t, datum = frame_times(30.0)
    keep = ~(((t > 5.0) & (t < 6.0)) | ((t > 15.0) & (t < 20.0)))  # a 1 s and a 5 s gap
    df = pd.DataFrame({"id": 1, "datum": datum[keep], "pos_lon": 25.0 * t[keep], "pos_lat": 1.875})
    out = _quiet(trajlab.impute_trajectories)(df, fps=30, max_gap_sec=3.0)
    secs = (pd.DatetimeIndex(out["datum"]) - T0).total_seconds()
    in_short_gap = (secs > 5.001) & (secs < 5.999)  # 1 ms margin: the grid step is 33 333 333 ns
    in_long_gap = (secs > 15.001) & (secs < 19.999)
    assert in_short_gap.sum() == 29 and out.loc[in_short_gap, "is_imputed"].all()
    assert in_long_gap.sum() == 0
    assert not out.loc[~in_short_gap, "is_imputed"].any()
    np.testing.assert_allclose(out["pos_lon"], 25.0 * secs, atol=1e-6)


def test_t6_imputation_runs_step3_kinematics(synthetic):
    """With imputation enabled, speed comes from Step 3 (B16): the true speed on the noise-free scenario."""
    out = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line, trajlab.PipelineConfig(enable_imputation=True))
    true_speed = pd.Series({v.id: v.speed * 3.6 for v in synthetic.vehicles})
    err = (out["speed"] - out["id"].map(true_speed)).abs()
    assert err.max() <= 0.05, f"max speed error {err.max():.3f} km/h"


# =============================================================================
# T7: Hoogendoorn units
# =============================================================================
@_EXPERIMENTAL
def test_t7_hoogendoorn_free_vehicles_use_time_headway():
    """Only vehicles with clearance / speed > threshold are classified as free.

    Constrained group: 90 km/h, 40 m headway (35.5 m clearance) -> 1.4 s.
    Free group: 130 km/h, 250 m headway (245.5 m clearance) -> 6.8 s.
    With ``threshold_headway = 5 s`` the free-speed distribution must
    therefore be 0 below 130 km/h and 1 from 130 km/h on.
    """
    n = 50
    df = pd.DataFrame(
        {
            "speed": [90.0] * n + [130.0] * n,
            "headway_front": [40.0] * n + [250.0] * n,
            "clearance_front": [35.5] * n + [245.5] * n,
            "rel_speed_front": 0.0,
        }
    )
    dsd = desired_speed.estimate_desired_speed_hoogendoorn(df, threshold_headway=5.0, max_speed_kmh=200).set_index(
        "v[km/h]"
    )
    fsd = dsd["Free_Speed_Distribution(v)"]
    assert fsd.loc[129] == pytest.approx(0.0) and fsd.loc[130] == pytest.approx(1.0), (
        f"F_free(129) = {fsd.loc[129]:.2f}, F_free(130) = {fsd.loc[130]:.2f}"
    )


@_EXPERIMENTAL
def test_t7_freeflow_uses_clearance_over_speed():
    """Free flow is decided by clearance / speed, not by guessing the unit of the headway.

    A vehicle at 36 km/h with 10 m clearance (14.5 m centre-to-centre
    headway) has a net time headway of 1.0 s and is constrained. The old
    "median > 15 means metres" heuristic read the 14.5 m headway as seconds
    and classified the vehicle as free.
    """
    t, datum = frame_times(10.0)
    df = pd.DataFrame(
        {
            "id": 1,
            "datum": datum,
            "speed": 36.0,
            "acceleration": 0.0,
            "headway_front": 14.5,
            "clearance_front": 10.0,
            "clearance_front_left": np.nan,
        }
    )
    out = desired_speed.estimate_desired_speed_freeflow(df, headway_freeflow=5.0)
    assert out.loc[0, "influenced"] == 2, out.to_dict("records")


@_EXPERIMENTAL
def test_t7_freeflow_ignores_strong_braking():
    """Frames with |acceleration| >= 1 m/s^2 do not set the desired speed (absolute value)."""
    t, datum = frame_times(10.0)
    speed = np.where(t < 5.0, 120.0, 100.0)
    accel = np.where(t < 5.0, -2.0, 0.0)  # fast but braking hard in the first half
    df = pd.DataFrame({"id": 1, "datum": datum, "speed": speed, "acceleration": accel})
    out = desired_speed.estimate_desired_speed_freeflow(df, headway_freeflow=5.0)
    assert out.loc[0, "desired_speed"] == pytest.approx(100.0)


# =============================================================================
# T8: missing length column
# =============================================================================
def test_t8_pipeline_without_length_uses_default():
    """Without a ``length`` column the pipeline runs and assumes 4.5 m."""
    sc = default_scenario(duration_s=15.0, include_length=False)
    assert "length" not in sc.gdf.columns
    out = run_pipeline_quietly(sc.gdf, sc.ref_line)
    pairs = out.dropna(subset=["id_front"])
    np.testing.assert_allclose(pairs["clearance_front"], pairs["headway_front"] - 4.5, atol=0.011)


# =============================================================================
# T9: determinism
# =============================================================================
def test_t9_pipeline_is_deterministic(synthetic, synthetic_out):
    """Two identical pipeline runs give identical output."""
    second = run_pipeline_quietly(synthetic.gdf, synthetic.ref_line)
    pd.testing.assert_frame_equal(pd.DataFrame(synthetic_out), pd.DataFrame(second))


def test_t9_lane_collapse_is_deterministic():
    """``collapse_and_standardize_lanes`` gives the same mapping on every call.

    Four equally populated raw lanes must be collapsed to three. The KMeans
    solution is then ambiguous, so an unseeded 10 000-point sample (B9)
    changed the chosen mapping from call to call.
    """
    rng = np.random.default_rng(0)
    raw_lane = np.repeat([1, 2, 3, 4], 3000)
    df = pd.DataFrame({"lane": raw_lane, "pos_lat": lane_center(raw_lane) + rng.normal(0, 0.3, raw_lane.size)})
    mappings = set()
    for _ in range(10):
        out = _quiet(trajlab.collapse_and_standardize_lanes)(df.copy(), max_lanes=3)
        mappings.add(tuple(out.groupby(raw_lane)["lane"].first()))
    assert len(mappings) == 1, f"{len(mappings)} different lane mappings in 10 calls: {sorted(mappings)}"


# =============================================================================
# T10: kinematics sanity
# =============================================================================
WINDOW = 121  # PipelineConfig.smooth_window_frames


def _constant_acceleration(noise_std: float, seed: int = 0):
    t, datum = frame_times(40.0)
    v0, a = 20.0, 1.5
    x_true = 10.0 + v0 * t + 0.5 * a * t**2
    rng = np.random.default_rng(seed)
    x = x_true + rng.normal(0.0, noise_std, t.size) if noise_std else x_true
    y = np.full_like(t, 1.875)
    _, _, speed_kmh, acc = trajlab.apply_kinematic_smoothing(
        x, y, datum.values, smooth_window_frames=WINDOW, poly_order=2
    )
    inner = slice(WINDOW, t.size - WINDOW)
    return (speed_kmh - (v0 + a * t) * 3.6)[inner], (acc - a)[inner]


def test_t10_constant_acceleration_noise_free():
    """Without noise, speed and acceleration are exact away from the edges.

    Tolerance: 0.01 km/h and 0.001 m/s^2 (numerical precision only; the
    quadratic Savitzky-Golay fit reproduces a parabola exactly).
    """
    speed_err, acc_err = _constant_acceleration(noise_std=0.0)
    assert np.abs(speed_err).max() < 0.01
    assert np.abs(acc_err).max() < 1e-3


def test_t10_constant_acceleration_with_noise():
    """With 5 cm position noise, speed and acceleration stay close.

    Tolerance: 0.5 km/h for speed and 0.1 m/s^2 for acceleration (maximum
    over the inner samples, seed 0). For white noise with sigma = 0.05 m and
    a 121-frame quadratic fit at 30 Hz, the standard deviation is about
    0.07 km/h for speed and 0.016 m/s^2 for acceleration, so these bounds are
    roughly 6-7 sigma.
    """
    speed_err, acc_err = _constant_acceleration(noise_std=0.05)
    assert np.abs(speed_err).max() < 0.5
    assert np.abs(acc_err).max() < 0.1


def test_t10_pipeline_recovers_constant_speed(synthetic, synthetic_out):
    """On the noise-free synthetic scenario, every vehicle's speed is its true speed.

    Tolerance: 0.05 km/h and 0.01 m/s^2. Output values are rounded to two
    decimals.
    """
    true_speed = pd.Series({v.id: v.speed * 3.6 for v in synthetic.vehicles})
    out = pd.DataFrame(synthetic_out)
    err = (out["speed"] - out["id"].map(true_speed)).abs()
    assert err.max() <= 0.05, f"max speed error {err.max():.3f} km/h"
    assert out["acceleration"].abs().max() <= 0.01


# =============================================================================
# B6: frame index of the lane-change worker
# =============================================================================
def test_lane_change_frame_index():
    """``frame_lc`` is the frame number of ``time_lc`` at the given frame rate."""
    df, _ = _single_lane_change_frame(1, 2, duration=4.0, total_s=20.0)
    lc = trajlab.detect_lane_changes(df, frame_rate=30.0)
    assert len(lc) == 1
    row = lc.iloc[0]
    expected = (row["time_lc"] - df["datum"].min()).total_seconds() * 30.0
    assert row["frame_lc"] == pytest.approx(expected, abs=0.5), (
        f"frame_lc={row['frame_lc']:.1f}, expected {expected:.1f}"
    )
