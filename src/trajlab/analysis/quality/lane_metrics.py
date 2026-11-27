# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Metrics for lane assignment, with and without ground truth.

The functions compare an estimated lane label per (vehicle, time) with a
ground-truth label on the same keys, or, without ground truth, measure how
plausible the estimated labels are on their own.

With ground truth:

* **Point-wise accuracy**: share of rows whose estimated lane equals the true
  lane, overall and per true lane, plus a confusion matrix (rows = true
  lane, columns = estimated lane).
* **Sequence accuracy**: share of vehicles whose whole label sequence is
  correct.
* **Lane-change events**: every label transition is an event at the first
  sample in the new lane. An estimated event *matches* a true one of the
  same vehicle and direction if their times differ by at most the tolerance
  (default 1 s); each event is matched at most once (closest first). From
  the matches: precision (share of estimated events that are real), recall
  (share of real events that were found), F1 (their harmonic mean) and the
  mean absolute time error of the matched pairs.
* **Spurious transitions per vehicle-km**: unmatched estimated events,
  divided by the distance driven by all vehicles.

Without ground truth (consistency):

* **Flicker**: transitions that are undone within ``flicker_window_s``
  (A -> B -> A within 2 s).
* **Space-time conflicts**: rows where another vehicle is in the same lane at
  the same time and the two overlap longitudinally (centre distance below
  the mean of the two lengths).
* **Transitions per vehicle-km** and the **agreement** between two methods.

All times are seconds, distances metres. Rows with a missing or negative
label (-1 = unassigned) are left out of accuracy and event metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab import conventions as C
from trajlab.typing import EventFrame, TrackFrame

#: Tolerance of the comparisons of times and step counts (floating-point guard).
EPS = 1e-9


def _valid(labels: pd.Series) -> pd.Series:
    """Mark labels that are present and not negative.

    Args:
        labels: Lane labels (-1 = unassigned).

    Returns:
        Boolean series, True where the label is present and >= 0.
    """
    return labels.notna() & (labels >= 0)


def _keyed(df: pd.DataFrame, lane_col: str, id_col: str, time_col: str) -> pd.DataFrame:
    """Index a label column by vehicle and time.

    Args:
        df: Frame with the ID, time and label columns.
        lane_col: Label column.
        id_col: Vehicle ID column.
        time_col: Time column.

    Returns:
        The label column indexed by ``(id_col, time_col)``; rows without a label dropped.
    """
    return df[[id_col, time_col, lane_col]].dropna(subset=[lane_col]).set_index([id_col, time_col])


def align_labels(
    est: pd.DataFrame,
    gt: pd.DataFrame,
    est_col: str = C.LANE_FIXED,
    gt_col: str = "lane_gt",
    id_col: str = C.ID,
    time_col: str = C.TIME,
) -> pd.DataFrame:
    """Join estimated and true labels on (id, time).

    Rows whose true label is missing or negative are dropped; a missing estimated label stays as -1 (counted as
    wrong).

    Args:
        est: Estimated labels with ``id_col``, ``time_col`` and ``est_col`` (e.g. a ``TrackFrame``).
        gt: True labels with ``id_col``, ``time_col`` and ``gt_col``.
        est_col: Estimated label column.
        gt_col: True label column.
        id_col: Vehicle ID column.
        time_col: Time column.

    Returns:
        Indexed by (id, time), with the integer columns ``gt`` and ``est``.
    """
    a = _keyed(est, est_col, id_col, time_col).rename(columns={est_col: "est"})
    b = _keyed(gt, gt_col, id_col, time_col).rename(columns={gt_col: "gt"})
    joined = b.join(a, how="left")
    joined = joined[_valid(joined["gt"])]
    joined["est"] = joined["est"].fillna(-1).astype(int)
    joined["gt"] = joined["gt"].astype(int)
    return joined


def lane_accuracy(joined: pd.DataFrame) -> dict[str, Any]:  # Any: floats, counts, a dict and a DataFrame
    """Compute the point-wise and sequence accuracy of aligned labels.

    Args:
        joined: Result of ``align_labels``.

    Returns:
        ``accuracy`` [-], 0 … 1, ``accuracy_per_lane`` (dict true lane -> accuracy), ``confusion`` (DataFrame, rows
        = true lane, columns = estimated lane, counts), ``sequence_accuracy`` (share of vehicles without any wrong
        row [-], 0 … 1) and ``n_rows`` / ``n_vehicles``.
    """
    if joined.empty:
        return {"accuracy": np.nan, "accuracy_per_lane": {}, "confusion": pd.DataFrame(),
                "sequence_accuracy": np.nan, "n_rows": 0, "n_vehicles": 0}  # fmt: skip
    correct = joined["est"] == joined["gt"]
    per_lane = correct.groupby(joined["gt"]).mean().to_dict()
    confusion = pd.crosstab(joined["gt"], joined["est"]).rename_axis(index="true", columns="estimated")
    per_vehicle = correct.groupby(level=0).all()
    return {
        "accuracy": float(correct.mean()),
        "accuracy_per_lane": {int(k): float(v) for k, v in per_lane.items()},  # type: ignore[call-overload]  # groupby keys are typed as Hashable
        "confusion": confusion,
        "sequence_accuracy": float(per_vehicle.mean()),
        "n_rows": int(len(joined)),
        "n_vehicles": int(len(per_vehicle)),
    }


def label_transitions(
    df: pd.DataFrame, lane_col: str = C.LANE_FIXED, id_col: str = C.ID, time_col: str = C.TIME
) -> pd.DataFrame:
    """List all label changes: one row per transition at the first sample in the new lane.

    Unassigned rows (missing or negative label) are skipped, i.e. A, -1, B counts as one transition A -> B.

    Args:
        df: Labels with ``id_col``, ``time_col`` and ``lane_col`` (e.g. a ``TrackFrame``).
        lane_col: Lane label column.
        id_col: Vehicle ID column.
        time_col: Time column.

    Returns:
        A frame (not one of the documented schemas) with ``id``, ``time`` (timestamp of the first sample in the new
        lane), ``lane_from``, ``lane_to`` and ``direction`` (+1 = to the left, i.e. higher lane index, -1 = to the
        right).
    """
    d = df[[id_col, time_col, lane_col]]
    d = d[_valid(d[lane_col])].sort_values([id_col, time_col])
    prev = d.groupby(id_col)[lane_col].shift()
    change = prev.notna() & (prev != d[lane_col])
    out = pd.DataFrame(
        {
            C.ID: d.loc[change, id_col].to_numpy(),
            "time": d.loc[change, time_col].to_numpy(),
            "lane_from": prev[change].astype(int).to_numpy(),
            "lane_to": d.loc[change, lane_col].astype(int).to_numpy(),
        }
    )
    out["direction"] = np.sign(out["lane_to"] - out["lane_from"]).astype(int)
    return out


def _seconds(t: npt.ArrayLike | pd.Series) -> npt.NDArray[np.float64]:
    """Convert timestamps or numbers to seconds as floats.

    Args:
        t: Datetime values or numbers already in seconds.

    Returns:
        Seconds since the epoch for datetimes [s], else the numbers as float.
    """
    t = pd.Series(t)
    if pd.api.types.is_datetime64_any_dtype(t):
        return (t - pd.Timestamp(0, tz=t.dt.tz)).dt.total_seconds().to_numpy()  # type: ignore[return-value]  # pandas-stubs type the seconds as floating
    return t.to_numpy(dtype=float)


def match_events(
    est: pd.DataFrame, gt: pd.DataFrame, tolerance_s: float = 1.0
) -> dict[str, Any]:  # Any: counts, floats and the DataFrame of pairs
    """Match estimated to true lane-change events (same vehicle and direction, |dt| <= tolerance).

    Greedy, closest pairs first; every event is used at most once.

    Args:
        est: Estimated transitions as returned by ``label_transitions``.
        gt: True transitions as returned by ``label_transitions``.
        tolerance_s: Maximum time difference [s].

    Returns:
        ``tp``, ``fp``, ``fn``, ``precision``, ``recall`` and ``f1`` ([-], 0 … 1), ``mae_s`` (mean absolute time
        error of matched pairs [s]) and ``matched`` (DataFrame of pairs: ``id``, ``est_index``, ``gt_index``,
        ``dt_s`` [s]).
    """
    pairs = []
    if len(est) and len(gt):
        e = est.assign(t_s=_seconds(est["time"]), idx=np.arange(len(est)))
        g = gt.assign(t_s=_seconds(gt["time"]), idx=np.arange(len(gt)))
        cand = e.merge(g, on=[C.ID, "direction"], suffixes=("_e", "_g"))
        cand["dt"] = cand["t_s_e"] - cand["t_s_g"]
        cand = cand[cand["dt"].abs() <= tolerance_s + EPS]
        cand = cand.reindex(cand["dt"].abs().sort_values(kind="stable").index)
        used_e, used_g = set(), set()
        for row in cand.itertuples(index=False):
            if row.idx_e in used_e or row.idx_g in used_g:
                continue
            used_e.add(row.idx_e)
            used_g.add(row.idx_g)
            pairs.append((row.id, row.idx_e, row.idx_g, row.dt))
    matched = pd.DataFrame(pairs, columns=[C.ID, "est_index", "gt_index", "dt_s"])
    tp = len(matched)
    fp, fn = len(est) - tp, len(gt) - tp
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    if tp + fp + fn == 0:
        f1 = np.nan
    else:
        f1 = 2 * tp / (2 * tp + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae_s": float(matched["dt_s"].abs().mean()) if tp else np.nan,
        "matched": matched,
    }


def vehicle_km(df: pd.DataFrame, id_col: str = C.ID, lon_col: str = C.POS_LON) -> float:
    """Compute the total distance driven by all vehicles.

    Args:
        df: Trajectories with ``id_col`` and ``lon_col`` (e.g. a ``TrackFrame``).
        id_col: Vehicle ID column.
        lon_col: Longitudinal position column [m].

    Returns:
        The sum of the ``lon_col`` range per vehicle [km].
    """
    span = df.groupby(id_col)[lon_col].agg(lambda s: s.max() - s.min())
    return float(span.sum() / 1000.0)


def label_flicker(transitions: pd.DataFrame, window_s: float = 2.0) -> int:
    """Count the transitions undone within ``window_s`` [s] (A -> B followed by B -> A).

    Args:
        transitions: Result of ``label_transitions``.
        window_s: Maximum time between the two transitions [s].

    Returns:
        The number of undone transitions.
    """
    if transitions.empty:
        return 0
    t = transitions.assign(_t=_seconds(transitions["time"])).sort_values([C.ID, "_t"])
    nxt = t.groupby(C.ID).shift(-1)
    undo = (
        nxt["lane_from"].eq(t["lane_to"])
        & nxt["lane_to"].eq(t["lane_from"])
        & ((nxt["_t"] - t["_t"]) <= window_s + EPS)
    )
    return int(undo.sum())


def conflict_rows(
    df: pd.DataFrame,
    lane_col: str = C.LANE_FIXED,
    id_col: str = C.ID,
    time_col: str = C.TIME,
    lon_col: str = C.POS_LON,
    length_col: str = C.LENGTH,
    default_length_m: float = C.DEFAULT_VEHICLE_LENGTH_M,
    margin_m: float = 0.0,
) -> pd.Series:
    """Mark the rows where another vehicle occupies the same lane at the same time and overlaps.

    Two vehicles overlap if ``|s1 - s2| < (L1 + L2) / 2 + margin_m`` (centre positions). Only neighbours in
    ``pos_lon`` order are compared, which finds every overlap of sorted intervals of similar length.

    Args:
        df: Trajectories with the ID, time, lane, position and optionally length columns (``TrackFrame`` names by
            default).
        lane_col: Lane label column.
        id_col: Vehicle ID column.
        time_col: Time column.
        lon_col: Longitudinal position column [m].
        length_col: Vehicle length column [m]; ``default_length_m`` where missing.
        default_length_m: Length of vehicles without one [m].
        margin_m: Additional distance that still counts as overlap [m].

    Returns:
        Boolean series on the index of ``df``.
    """
    d = df[[id_col, time_col, lane_col, lon_col]].copy()
    d["_len"] = df[length_col].fillna(default_length_m) if length_col in df.columns else default_length_m
    d = d[_valid(d[lane_col])].sort_values([time_col, lane_col, lon_col])
    same = (d[time_col].eq(d[time_col].shift())) & (d[lane_col].eq(d[lane_col].shift()))
    gap = d[lon_col] - d[lon_col].shift()
    limit = (d["_len"] + d["_len"].shift()) / 2 + margin_m
    hit_back = same & (gap < limit)
    hit = hit_back | hit_back.shift(-1, fill_value=False)
    return hit.reindex(df.index, fill_value=False)


def consistency_metrics(
    df: pd.DataFrame,
    lane_col: str = C.LANE_FIXED,
    flicker_window_s: float = 2.0,
    id_col: str = C.ID,
    time_col: str = C.TIME,
) -> dict[str, float]:
    """Measure the plausibility of one lane labelling without ground truth.

    Args:
        df: Trajectories (``TrackFrame``) with ``id``, ``datum``, ``pos_lon`` [m], the label column and optionally
            ``length`` [m].
        lane_col: Lane label column.
        flicker_window_s: Window for undone transitions [s].
        id_col: Vehicle ID column.
        time_col: Time column.

    Returns:
        ``transitions``, ``transitions_per_vehicle_km`` [1/km], ``flicker`` (count), ``flicker_per_vehicle_km``
        [1/km], ``conflict_rate`` (share of rows in a space-time conflict [-], 0 … 1) and ``vehicle_km`` [km].
    """
    trans = label_transitions(df, lane_col, id_col, time_col)
    vkm = vehicle_km(df, id_col)
    flicker = label_flicker(trans, flicker_window_s)
    conflicts = conflict_rows(df, lane_col, id_col, time_col)
    return {
        "transitions": int(len(trans)),
        "transitions_per_vehicle_km": len(trans) / vkm if vkm else np.nan,
        "flicker": flicker,
        "flicker_per_vehicle_km": flicker / vkm if vkm else np.nan,
        "conflict_rate": float(conflicts.mean()) if len(conflicts) else np.nan,
        "vehicle_km": vkm,
    }


def method_agreement(
    a: pd.DataFrame,
    b: pd.DataFrame,
    col_a: str = C.LANE_FIXED,
    col_b: str | None = None,
    id_col: str = C.ID,
    time_col: str = C.TIME,
) -> dict[str, Any]:  # Any: float, count and a Series
    """Measure the agreement of two labellings on their common (id, time) keys.

    Args:
        a: First labelling: frame with ``id_col``, ``time_col`` and ``col_a`` (e.g. a ``TrackFrame``).
        b: Second labelling: frame with ``id_col``, ``time_col`` and ``col_b``.
        col_a: Label column of ``a``.
        col_b: Label column of ``b``; ``col_a`` when None.
        id_col: Vehicle ID column.
        time_col: Time column.

    Returns:
        ``agreement`` (share of equal rows [-], 0 … 1), ``n_rows`` and ``per_vehicle`` (Series id -> share of equal
        rows).
    """
    col_b = col_b or col_a
    joined = _keyed(a, col_a, id_col, time_col).join(
        _keyed(b, col_b, id_col, time_col), how="inner", lsuffix="_a", rsuffix="_b"
    )
    if col_a == col_b:
        ca, cb = f"{col_a}_a", f"{col_b}_b"
    else:
        ca, cb = col_a, col_b
    equal = joined[ca] == joined[cb]
    return {
        "agreement": float(equal.mean()) if len(equal) else np.nan,
        "n_rows": int(len(equal)),
        "per_vehicle": equal.groupby(level=0).mean(),
    }


def evaluate_lanes(
    est: TrackFrame,
    gt: pd.DataFrame | None = None,
    est_col: str = C.LANE_FIXED,
    gt_col: str = "lane_gt",
    tolerance_s: float = 1.0,
    flicker_window_s: float = 2.0,
) -> dict[str, float]:
    """Compute all lane metrics of one estimate in a flat dict (ground-truth metrics only if ``gt`` is given).

    Args:
        est: Estimated output (``TrackFrame``) with ``id``, ``datum``, ``pos_lon`` [m] and ``est_col`` (and
            ``length`` for conflicts).
        gt: Ground truth with ``id``, ``datum`` and ``gt_col``; may be the same frame as ``est``.
        est_col: Estimated label column.
        gt_col: True label column.
        tolerance_s: Event matching tolerance [s].
        flicker_window_s: Window for undone transitions [s].

    Returns:
        Flat dict of scalars: the ``consistency_metrics`` and, with ground truth, ``accuracy``,
        ``sequence_accuracy``, ``n_rows``, ``n_vehicles``, ``lc_true``, ``lc_est``, ``lc_precision``,
        ``lc_recall``, ``lc_f1``, ``lc_mae_s`` [s], ``spurious_per_vehicle_km`` and ``accuracy_lane_<lane>``.
    """
    out = consistency_metrics(est, est_col, flicker_window_s)
    if gt is None:
        return out
    joined = align_labels(est, gt, est_col, gt_col)
    acc = lane_accuracy(joined)
    keys = joined.index.to_frame(index=False)
    est_on_keys = est.merge(keys, on=[C.ID, C.TIME])
    gt_on_keys = gt.merge(keys, on=[C.ID, C.TIME])
    ev = match_events(label_transitions(est_on_keys, est_col), label_transitions(gt_on_keys, gt_col), tolerance_s)
    vkm = vehicle_km(est_on_keys) if C.POS_LON in est_on_keys.columns else np.nan
    out.update(
        accuracy=acc["accuracy"],
        sequence_accuracy=acc["sequence_accuracy"],
        n_rows=acc["n_rows"],
        n_vehicles=acc["n_vehicles"],
        lc_true=ev["tp"] + ev["fn"],
        lc_est=ev["tp"] + ev["fp"],
        lc_precision=ev["precision"],
        lc_recall=ev["recall"],
        lc_f1=ev["f1"],
        lc_mae_s=ev["mae_s"],
        spurious_per_vehicle_km=ev["fp"] / vkm if vkm else np.nan,
    )
    for lane, value in acc["accuracy_per_lane"].items():
        out[f"accuracy_lane_{lane}"] = value
    return out


# =============================================================================
# In-lane overtakings: a quality measure without ground truth
# =============================================================================
#: Class labels (lower case) counted as heavy goods vehicles / buses.
HGV_CLASSES = ("truck", "heavy vehicle", "heavy_vehicle", "bus", "trailer", "hgv", "lkw", "semitrailer")
#: Class labels (lower case) excluded from in-lane overtakings by default.
MOTORCYCLE_CLASSES = ("motorcycle", "motorbike", "narrow_vehicle", "krad")


def class_group(
    label: object, hgv_classes: Sequence[str] = HGV_CLASSES, motorcycle_classes: Sequence[str] = MOTORCYCLE_CLASSES
) -> str:
    """Group a class label (case-insensitive) into ``"hgv"``, ``"motorcycle"`` or ``"car"``.

    Args:
        label: Class label; anything not listed is ``"car"`` (e.g. car, van, medium vehicle).
        hgv_classes: Lower-case labels of heavy goods vehicles and buses.
        motorcycle_classes: Lower-case labels of motorcycles.

    Returns:
        The group.
    """
    name = str(label).strip().lower()
    if name in motorcycle_classes:
        return "motorcycle"
    if name in hgv_classes:
        return "hgv"
    return "car"


def _runs(values: npt.NDArray[np.float64]) -> list[tuple[int, int]]:
    """Find the runs of equal values.

    Args:
        values: Sequence of values.

    Returns:
        ``(start, end)`` index pairs (end exclusive), one per run.
    """
    if len(values) == 0:
        return []
    change = np.flatnonzero(np.diff(values) != 0) + 1
    bounds = np.concatenate([[0], change, [len(values)]])
    return list(zip(bounds[:-1], bounds[1:]))


def _time_index(times: pd.Series) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.int64], float]:
    """Index the rows on the sorted unique times.

    Args:
        times: Timestamps or seconds.

    Returns:
        Integer index of every row on the sorted unique times, the unique times [ns] and the median step [s].
    """
    t_ns = times
    if pd.api.types.is_datetime64_any_dtype(t_ns):
        if t_ns.dt.tz is not None:
            t_ns = t_ns.dt.tz_convert("UTC").dt.tz_localize(None)
        t_ns = t_ns.astype("datetime64[ns]").astype(np.int64)
    else:
        t_ns = (t_ns.astype(float) * 1e9).round().astype(np.int64)
    unique = np.unique(t_ns.to_numpy())
    step_ns = float(np.median(np.diff(unique))) if len(unique) > 1 else 1e9
    return np.searchsorted(unique, t_ns.to_numpy()), unique, step_ns / 1e9  # type: ignore[return-value]  # numpy stubs type the integers generically


def in_lane_overtakings(
    df: pd.DataFrame,
    lane_col: str = C.LANE_FIXED,
    min_persistence_sec: float = 0.5,
    deadband_m: float = 1.0,
    exclude_classes: Sequence[str] = MOTORCYCLE_CLASSES,
    hgv_classes: Sequence[str] = HGV_CLASSES,
    id_col: str = C.ID,
    time_col: str = C.TIME,
    lon_col: str = C.POS_LON,
    class_col: str = C.CLASS,
) -> dict[str, Any]:  # Any: the events DataFrame and the summary dict
    """Find vehicle pairs that swap their longitudinal order while both stay in the same lane.

    Two vehicles in one lane cannot pass each other without one of them
    leaving the lane, so on motorways (motorcycles aside) every such
    *in-lane overtaking* points to a lane-assignment error or a position bias
    (e.g. the perspective offset of tall vehicles). The measure needs no
    ground truth.

    Only *clean* rows count: a valid lane label, not flagged
    ``is_changing_lane`` or ``is_lateral_excursion`` (if the columns exist)
    and not of an excluded class. For a pair, the maximal common intervals
    in which both are clean in the same lane at consecutive time steps are
    considered. Inside an interval the order of the two is the sign of
    ``pos_lon_i - pos_lon_j`` where the difference lies outside the band
    ``+-deadband_m`` (and undefined inside it; a real overtaking in one lane
    has to pass through the band, two vehicles cannot stand side by side in
    one lane). Runs of a defined order shorter than ``min_persistence_sec``
    are ignored, and every change of order between two remaining runs is one
    overtaking. Band and persistence keep position noise of near-equal
    vehicles from counting.

    Candidate pairs are found efficiently: per lane and time step, the clean
    vehicles that stay clean in the same lane at the next step are sorted by
    ``pos_lon``; only where their order at the next step is no longer sorted
    are the pairs examined in detail.

    The vehicles must share a common time grid (e.g. the pipeline output).

    Args:
        df: Trajectories (``TrackFrame``) with ``id``, ``datum``, ``pos_lon`` [m], ``lane_col`` and optionally
            ``class``, ``is_changing_lane``, ``is_lateral_excursion``.
        lane_col: Lane label column.
        min_persistence_sec: Minimum duration of the reversed order (and of the order before it) [s].
        deadband_m: Hysteresis band around equal positions [m].
        exclude_classes: Class labels (case-insensitive) left out.
        hgv_classes: Class labels counted as HGV for the class pairs.
        id_col: Vehicle ID column.
        time_col: Time column.
        lon_col: Longitudinal position column [m].
        class_col: Class column.

    Returns:
        ``events``: DataFrame with ``time`` (first sample after the positions cross), ``lane``, ``pos_lon`` (mean
        of the two [m]), ``id_ahead`` (vehicle that moves ahead), ``id_behind``, ``class_ahead``,
        ``class_behind``, ``class_pair`` (``car-car``, ``car-hgv``, ``hgv-hgv``) and ``duration_s`` (how long the
        new order lasts within the interval [s]); ``summary``: dict with ``events``, ``vehicle_hours``,
        ``vehicle_km``, ``per_vehicle_hour``, ``per_100_vehicle_km`` and the counts and rates per class pair
        (``events_car-hgv``, ``per_100_vehicle_km_car-hgv``, ...).
    """
    d = df[[id_col, time_col, lane_col, lon_col]].copy()
    d["_cls"] = df[class_col].astype(str) if class_col in df.columns else "car"
    excluded = {c.lower() for c in exclude_classes}
    not_excluded = ~d["_cls"].str.lower().isin(excluded)
    clean = _valid(d[lane_col]) & not_excluded
    for flag in (C.IS_CHANGING_LANE, C.IS_LATERAL_EXCURSION):
        if flag in df.columns:
            clean &= ~df[flag].fillna(False).astype(bool)
    d["_ti"], times, dt_s = _time_index(d[time_col])

    # Exposure: all vehicles of the counted classes.
    exposure = d[not_excluded]
    spans = exposure.groupby(id_col)["_ti"].agg(["min", "max"])
    vehicle_hours = float(((spans["max"] - spans["min"]) * dt_s).sum() / 3600.0)
    vkm = vehicle_km(exposure, id_col, lon_col) if len(exposure) else 0.0

    c = d[clean][[id_col, "_ti", lane_col, lon_col, "_cls"]]
    nxt = c[[id_col, "_ti", lane_col, lon_col]].rename(columns={lon_col: "_lon_next"})
    nxt = nxt.assign(_ti=nxt["_ti"] - 1)
    cont = c.merge(nxt, on=[id_col, "_ti", lane_col], how="inner")
    cont = cont.sort_values([lane_col, "_ti", lon_col], kind="stable")
    same_group = cont[lane_col].eq(cont[lane_col].shift()) & cont["_ti"].eq(cont["_ti"].shift())
    descent = same_group & (cont["_lon_next"] < cont["_lon_next"].shift())
    groups = cont.loc[descent, [lane_col, "_ti"]].drop_duplicates()

    pairs = set()
    if len(groups):
        cand = cont.merge(groups, on=[lane_col, "_ti"])
        for _, g in cand.groupby([lane_col, "_ti"]):
            ids, cur, new = g[id_col].to_numpy(), g[lon_col].to_numpy(), g["_lon_next"].to_numpy()
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    if np.sign(cur[a] - cur[b]) != np.sign(new[a] - new[b]):
                        pairs.add(tuple(sorted((ids[a], ids[b]), key=str)))

    min_steps = max(1, int(np.ceil(min_persistence_sec / dt_s - EPS)))
    by_id = {vid: g.set_index("_ti") for vid, g in c.groupby(id_col)} if pairs else {}
    events = []
    for i, j in sorted(pairs, key=lambda p: (str(p[0]), str(p[1]))):
        common = by_id[i][[lane_col, lon_col, "_cls"]].join(
            by_id[j][[lane_col, lon_col, "_cls"]], how="inner", rsuffix="_j"
        )
        common = common[common[lane_col] == common[f"{lane_col}_j"]].sort_index()
        if common.empty:
            continue
        ti = common.index.to_numpy()
        lon_i, lon_j = common[lon_col].to_numpy(), common[f"{lon_col}_j"].to_numpy()
        for seg in np.split(np.arange(len(ti)), np.flatnonzero(np.diff(ti) != 1) + 1):
            diff = lon_i[seg] - lon_j[seg]
            sign = np.where(diff > deadband_m, 1.0, np.where(diff < -deadband_m, -1.0, 0.0))
            kept = [(s, e) for s, e in _runs(sign) if sign[s] != 0 and e - s >= min_steps]
            for (s0, e0), (s1, e1) in zip(kept[:-1], kept[1:]):
                if sign[s1] == sign[s0]:
                    continue
                # Crossing: first sample after the last one whose raw difference had the old sign.
                between = np.arange(e0 - 1, s1 + 1)
                not_new = np.flatnonzero(np.sign(diff[between]) != sign[s1])
                row = seg[between[not_new[-1] + 1]] if len(not_new) else seg[s1]
                ahead_is_i = sign[s1] > 0
                cls_i, cls_j = common["_cls"].iloc[row], common["_cls_j"].iloc[row]
                pair_groups = sorted([class_group(cls_i, hgv_classes), class_group(cls_j, hgv_classes)])
                events.append(
                    {
                        "time": times[ti[row]],
                        "lane": int(common[lane_col].iloc[row]),
                        "pos_lon": float((lon_i[row] + lon_j[row]) / 2),
                        "id_ahead": i if ahead_is_i else j,
                        "id_behind": j if ahead_is_i else i,
                        "class_ahead": cls_i if ahead_is_i else cls_j,
                        "class_behind": cls_j if ahead_is_i else cls_i,
                        "class_pair": "-".join(pair_groups),
                        "duration_s": (e1 - s1) * dt_s,
                    }
                )
    columns = ["time", "lane", "pos_lon", "id_ahead", "id_behind", "class_ahead", "class_behind", "class_pair",
               "duration_s"]  # fmt: skip
    ev = pd.DataFrame(events, columns=columns)
    if len(ev):
        ev["time"] = pd.to_datetime(ev["time"].astype(np.int64), unit="ns")
    summary = {
        "events": int(len(ev)),
        "vehicle_hours": vehicle_hours,
        "vehicle_km": vkm,
        "per_vehicle_hour": len(ev) / vehicle_hours if vehicle_hours else np.nan,
        "per_100_vehicle_km": 100.0 * len(ev) / vkm if vkm else np.nan,
    }
    for pair in ("car-car", "car-hgv", "hgv-hgv"):
        n = int((ev["class_pair"] == pair).sum())
        summary[f"events_{pair}"] = n
        summary[f"per_100_vehicle_km_{pair}"] = 100.0 * n / vkm if vkm else np.nan
    return {"events": ev, "summary": summary}


def order_swaps(
    df: pd.DataFrame,
    lat_col: str = C.POS_LAT,
    max_lateral_m: float = 6.0,
    deadband_m: float = 1.0,
    min_persistence_sec: float = 0.5,
    neighbours: int = 12,
    exclude_classes: Sequence[str] = MOTORCYCLE_CLASSES,
    hgv_classes: Sequence[str] = HGV_CLASSES,
    id_col: str = C.ID,
    time_col: str = C.TIME,
    lon_col: str = C.POS_LON,
    class_col: str = C.CLASS,
) -> pd.DataFrame:
    """Find every change of the longitudinal order of two vehicles, without lane labels (ANT 2027).

    The order of a pair is the sign of ``pos_lon_i - pos_lon_j`` outside the band ``+-deadband_m``;
    runs of one order shorter than ``min_persistence_sec`` are ignored (as in ``in_lane_overtakings``,
    but over the whole common lifetime of the pair, whatever its labels). A *swap episode* runs from
    the last sample of the old order to the first sample of the new one (the passage through the
    band). Candidate pairs: vehicles at most ``neighbours`` places apart in the order along the road
    at one time step whose order differs at the next, and at most ``max_lateral_m`` apart laterally
    there.

    Args:
        df: Trajectories (``TrackFrame``) with ``id``, ``datum``, ``pos_lon`` [m], the lateral column and
            optionally ``class``, on a common time grid.
        lat_col: Lateral position column [m].
        max_lateral_m: Maximum lateral distance of a candidate pair [m].
        deadband_m: Hysteresis band around equal positions [m].
        min_persistence_sec: Minimum duration of an order [s].
        neighbours: Maximum distance of a candidate pair in the order along the road (places).
        exclude_classes: Class labels (case-insensitive) left out.
        hgv_classes: Class labels counted as HGV for the class pairs.
        id_col: Vehicle ID column.
        time_col: Time column.
        lon_col: Longitudinal position column [m].
        class_col: Class column.

    Returns:
        One row per swap: ``id_ahead``, ``id_behind`` (order after the swap), ``time_start``, ``time_end``
        (episode), ``time`` (first sample after the raw positions cross), ``pos_lon`` [m], ``lat_dist_cross``
        (|d_i - d_j| at the crossing [m]), ``lat_dist_max`` and ``lat_dist_min`` over the episode [m],
        ``class_ahead``, ``class_behind``, ``class_pair``.
    """
    d = df[[id_col, time_col, lon_col, lat_col]].copy()
    d["_cls"] = df[class_col].astype(str) if class_col in df.columns else "car"
    d = d[~d["_cls"].str.lower().isin({c.lower() for c in exclude_classes})]
    d["_ti"], times, dt_s = _time_index(d[time_col])
    nxt = d[[id_col, "_ti", lon_col]].rename(columns={lon_col: "_lon_next"})
    nxt["_ti"] = nxt["_ti"] - 1
    cont = d.merge(nxt, on=[id_col, "_ti"], how="inner").sort_values(["_ti", lon_col], kind="stable")
    ids, ti = cont[id_col].to_numpy(), cont["_ti"].to_numpy()
    lon, lon_next, lat = cont[lon_col].to_numpy(), cont["_lon_next"].to_numpy(), cont[lat_col].to_numpy()
    pairs = set()
    for off in range(1, neighbours + 1):
        a, b = np.arange(len(ids) - off), np.arange(off, len(ids))
        flip = np.sign(lon[a] - lon[b]) != np.sign(lon_next[a] - lon_next[b])  # also catches exact ties
        hit = (ti[a] == ti[b]) & flip & (np.abs(lat[a] - lat[b]) <= max_lateral_m)
        for i, j in zip(ids[a[hit]], ids[b[hit]]):
            pairs.add(tuple(sorted((i, j), key=str)))
    min_steps = max(1, int(np.ceil(min_persistence_sec / dt_s - EPS)))
    by_id = {vid: g.set_index("_ti")[[lon_col, lat_col, "_cls"]] for vid, g in d.groupby(id_col)} if pairs else {}
    rows = []
    for i, j in sorted(pairs, key=lambda p: (str(p[0]), str(p[1]))):
        common = by_id[i].join(by_id[j], how="inner", rsuffix="_j").sort_index()
        t_idx = common.index.to_numpy()
        lon_i, lon_j = common[lon_col].to_numpy(), common[f"{lon_col}_j"].to_numpy()
        lat_d = np.abs(common[lat_col].to_numpy() - common[f"{lat_col}_j"].to_numpy())
        for seg in np.split(np.arange(len(t_idx)), np.flatnonzero(np.diff(t_idx) != 1) + 1):
            diff = lon_i[seg] - lon_j[seg]
            sign = np.where(diff > deadband_m, 1.0, np.where(diff < -deadband_m, -1.0, 0.0))
            kept = [(s, e) for s, e in _runs(sign) if sign[s] != 0 and e - s >= min_steps]
            for (s0, e0), (s1, _e1) in zip(kept[:-1], kept[1:]):
                if sign[s1] == sign[s0]:
                    continue
                between = np.arange(e0 - 1, s1 + 1)
                not_new = np.flatnonzero(np.sign(diff[between]) != sign[s1])
                cross = seg[between[not_new[-1] + 1]] if len(not_new) else seg[s1]
                ep = seg[between]
                ahead_is_i = sign[s1] > 0
                ci, cj = common["_cls"].iloc[cross], common["_cls_j"].iloc[cross]
                rows.append(
                    {
                        "id_ahead": i if ahead_is_i else j,
                        "id_behind": j if ahead_is_i else i,
                        "time_start": times[t_idx[ep[0]]],
                        "time_end": times[t_idx[ep[-1]]],
                        "time": times[t_idx[cross]],
                        "pos_lon": float((lon_i[cross] + lon_j[cross]) / 2),
                        "lat_dist_cross": float(lat_d[cross]),
                        "lat_dist_max": float(lat_d[ep].max()),
                        "lat_dist_min": float(lat_d[ep].min()),
                        "class_ahead": ci if ahead_is_i else cj,
                        "class_behind": cj if ahead_is_i else ci,
                        "class_pair": "-".join(sorted([class_group(ci, hgv_classes), class_group(cj, hgv_classes)])),
                    }
                )
    cols = ["id_ahead", "id_behind", "time_start", "time_end", "time", "pos_lon", "lat_dist_cross",
            "lat_dist_max", "lat_dist_min", "class_ahead", "class_behind", "class_pair"]  # fmt: skip
    out = pd.DataFrame(rows, columns=cols)
    for c in ("time_start", "time_end", "time"):
        out[c] = pd.to_datetime(out[c].astype(np.int64), unit="ns")
    return out


def robust_in_lane_overtakings(
    swaps: pd.DataFrame,
    df: TrackFrame,
    lane_col: str = C.LANE_FIXED,
    lane_changes: EventFrame | None = None,
    offset_s: float = 2.0,
    id_col: str = C.ID,
    time_col: str = C.TIME,
) -> pd.DataFrame:
    """Classify order swaps as label-robust in-lane overtakings (ANT 2027).

    A swap of ``order_swaps`` counts if both vehicles carry the same valid lane label ``offset_s``
    before the start and ``offset_s`` after the end of the swap episode, the same lane at both times,
    whatever their labels during the episode (a conflict re-assignment during the overlap does not
    hide it). A lane change of either vehicle (``lane_changes``: ``id``, ``time_start``,
    ``time_end``) overlapping that window exempts the pair. Swaps for which a label is missing (a
    vehicle not observed at one of the two times) are ``undetermined``.

    Args:
        swaps: Result of ``order_swaps``.
        df: Trajectories (``TrackFrame``) with the ID, time and lane columns.
        lane_col: Lane label column.
        lane_changes: Lane-change events (``EventFrame``; uses ``id``, ``time_start``, ``time_end``), optional.
        offset_s: Distance of the label checks before and after the episode [s].
        id_col: Vehicle ID column.
        time_col: Time column.

    Returns:
        ``swaps`` with ``lane_before``, ``lane_after`` (common lane or NaN) and ``status`` (``in_lane``,
        ``different_lanes``, ``exempt_lane_change``, ``undetermined``).
    """
    d = df[[id_col, time_col, lane_col]].copy()
    d["_ti"], times, _ = _time_index(d[time_col])
    key = pd.MultiIndex.from_arrays([d[id_col].to_numpy(), d["_ti"].to_numpy()])
    lab = pd.Series(d[lane_col].to_numpy(dtype=float), index=key)
    lab = lab[~lab.index.duplicated()]
    off = pd.Timedelta(seconds=offset_s)

    def ti_of(t: pd.Series) -> npt.NDArray[np.intp]:
        """Find the nearest grid time of every timestamp.

        Args:
            t: Timestamps.

        Returns:
            Index into the sorted unique grid times, one per timestamp.
        """
        t_ns = pd.to_datetime(t).astype("datetime64[ns]").astype(np.int64).to_numpy()
        idx = np.clip(np.searchsorted(times, t_ns), 0, len(times) - 1)
        prev = np.clip(idx - 1, 0, len(times) - 1)
        return np.where(np.abs(times[prev] - t_ns) < np.abs(times[idx] - t_ns), prev, idx)

    def get(ids: npt.NDArray[Any], tis: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:  # Any: vehicle IDs
        """Look up the lane labels of vehicles at grid steps.

        Args:
            ids: Vehicle IDs.
            tis: Grid-step indices, one per ID.

        Returns:
            The labels, NaN where the vehicle is not observed at that step.
        """
        return lab.reindex(pd.MultiIndex.from_arrays([ids, tis])).to_numpy(dtype=float)

    out = swaps.copy()
    if out.empty:
        return out.assign(lane_before=np.nan, lane_after=np.nan, status=pd.Series(dtype=str))
    tb, ta = ti_of(out["time_start"] - off), ti_of(out["time_end"] + off)
    a_ids, b_ids = out["id_ahead"].to_numpy(), out["id_behind"].to_numpy()
    la_b, lb_b, la_a, lb_a = get(a_ids, tb), get(b_ids, tb), get(a_ids, ta), get(b_ids, ta)
    labels = np.vstack([la_b, lb_b, la_a, lb_a])
    missing = np.isnan(labels).any(axis=0) | (np.nan_to_num(labels, nan=-1.0) < 0).any(axis=0)
    same = (la_b == lb_b) & (la_a == lb_a) & (la_b == la_a)
    out["lane_before"] = np.where(la_b == lb_b, la_b, np.nan)
    out["lane_after"] = np.where(la_a == lb_a, la_a, np.nan)
    exempt = np.zeros(len(out), dtype=bool)
    if lane_changes is not None and len(lane_changes):
        lc = lane_changes[[C.ID, "time_start", "time_end"]].copy()
        lc["time_start"], lc["time_end"] = pd.to_datetime(lc["time_start"]), pd.to_datetime(lc["time_end"])
        by = {k: (g["time_start"].to_numpy(), g["time_end"].to_numpy()) for k, g in lc.groupby(C.ID)}
        w0, w1 = (out["time_start"] - off).to_numpy(), (out["time_end"] + off).to_numpy()
        for k in range(len(out)):
            for v in (a_ids[k], b_ids[k]):
                g = by.get(v)
                if g is not None and ((g[0] <= w1[k]) & (g[1] >= w0[k])).any():
                    exempt[k] = True
    out["status"] = np.select(
        [missing, exempt, same], ["undetermined", "exempt_lane_change", "in_lane"], "different_lanes"
    )
    return out


#: Why a leader change is explained (``detect_leader_changes``, ANT 2027 definition), in the order of the checks: a
#: detected lane change of the vehicle itself, of the old leader (cut-out) or of the new leader (cut-in), or the old
#: leader's track ends.
LEADER_CHANGE_REASONS = ("ego", "old", "new", "exit", "unexplained")
#: Split of the leader changes on fragmented data (``detect_leader_changes``, column ``split``).
LEADER_CHANGE_SPLITS = ("lane_change", "old_leader_end", "new_leader_start", "unexplained")


def compute_leaders(df: TrackFrame, lane_col: str = C.LANE_FIXED) -> pd.DataFrame:
    """Return the leader of every sample, recomputed from the lane labels ``lane_col``.

    The leader is the nearest vehicle ahead in the same lane at the same time (``compute_surroundings``).

    Args:
        df: Trajectories on a common time grid (``TrackFrame``) with ``id``, ``datum``, ``pos_lon``, ``speed``,
            ``length`` and ``lane_col``.
        lane_col: Lane label column.

    Returns:
        A frame (not one of the documented schemas) with ``id``, ``datum`` and ``id_front`` (NaN: no leader), sorted
        by ``id`` and ``datum``, with a fresh index.
    """
    from trajlab.analysis.interactions.surroundings import compute_surroundings

    cols = [C.ID, C.TIME, C.POS_LON, C.SPEED, C.LENGTH, lane_col]
    s = compute_surroundings(df[cols].rename(columns={lane_col: C.LANE}), lane_col=C.LANE)
    return s[[C.ID, C.TIME, C.ID_FRONT]].sort_values([C.ID, C.TIME]).reset_index(drop=True)


def detect_leader_changes(
    df: TrackFrame,
    lane_changes: pd.DataFrame,
    lane_col: str = C.LANE_FIXED,
    *,
    leaders: pd.DataFrame | None = None,
    label_changes: pd.DataFrame | None = None,
    window_s: float = 2.0,
) -> pd.DataFrame:
    """Find the leader changes and why each is explained, as in ANT 2027, with a split for fragmented data.

    A leader change is a change of the leader of a vehicle (``compute_leaders`` on ``lane_col``) from one vehicle to
    another or to none. Definition of the ANT 2027 paper: a change is explained if, within ``window_s`` of it, a
    *detected* lane change (``lane_changes``) of the vehicle itself (``ego``), of the old leader (``old``, cut-out)
    or of the new leader (``new``, cut-in) overlaps, or the old leader's track ends (``exit``, it leaves the
    section); otherwise it is ``unexplained``. Re-assignments of the lane labels without a detected lane change do
    not explain anything.

    On fragmented data (camera hand-overs, short provider fragments) most track ends and starts are fragment
    boundaries, not vehicles leaving or entering. ``split`` therefore separates: ``lane_change`` (ego, old, new),
    ``old_leader_end`` (the old leader's track ends within ``window_s``, ANT ``exit``), ``new_leader_start`` (else,
    the new leader's track begins within ``window_s`` before the change; unexplained by the ANT definition) and
    ``unexplained`` (the rest). The ANT count of unexplained changes is ``new_leader_start + unexplained``.

    Args:
        df: Trajectories on a common time grid (``TrackFrame``; ``id``, ``datum``, ``pos_lon``, ``speed``,
            ``length``, ``lane_col``), cut to the section analysed.
        lane_changes: The detected lane changes that explain a change: ``id``, ``time_start``, ``time_end`` (e.g. the
            ``lane_change`` rows of the event table, or label transitions with ``time_start = time_end``).
        lane_col: Lane label column.
        leaders: Result of ``compute_leaders(df, lane_col)`` if already computed; None computes it.
        label_changes: Label transitions of ``lane_col`` (``id``, ``time``; e.g. ``label_transitions``) for the
            earlier, partly circular definition ``explained_old``, in which any label change explains; None leaves
            the column out.
        window_s: Half width of the explanation window [s].

    Returns:
        One row per leader change: ``id``, ``datum`` (first sample with the new leader), ``id_front`` (new leader,
        NaN: none), ``id_front_before`` (old leader), ``reason`` (one of ``LEADER_CHANGE_REASONS``), ``explained``
        (ANT definition), ``old_leader_ends``, ``new_leader_starts`` (track boundaries within ``window_s``),
        ``split`` (one of ``LEADER_CHANGE_SPLITS``) and, with ``label_changes``, ``explained_old``.
    """
    s = compute_leaders(df, lane_col) if leaders is None else leaders
    prev = s.groupby(C.ID)[C.ID_FRONT].shift()
    same_vehicle = s[C.ID].eq(s[C.ID].shift())
    change = same_vehicle & prev.notna() & (s[C.ID_FRONT].fillna(-1) != prev)
    ev = s.loc[change, [C.ID, C.TIME, C.ID_FRONT]].assign(id_front_before=prev[change].to_numpy())
    w = pd.Timedelta(seconds=window_s)
    first = df.groupby(C.ID)[C.TIME].min()
    last = df.groupby(C.ID)[C.TIME].max()
    explain = _intervals(lane_changes, "time_start", "time_end")
    by_label = _intervals(label_changes, "time", "time")

    def hit(by: dict[Any, tuple[npt.NDArray[Any], npt.NDArray[Any]]], v: Any, lo: Any, hi: Any) -> bool:  # Any: ids
        """Return whether an interval of vehicle ``v`` overlaps ``[lo, hi]``.

        Args:
            by: Vehicle ID -> start and end times of its intervals.
            v: Vehicle ID; NaN for no vehicle.
            lo: Start of the window.
            hi: End of the window.

        Returns:
            True if one of the vehicle's intervals overlaps the window.
        """
        if pd.isna(v) or v not in by:
            return False
        a, b = by[v]
        return bool(((a <= hi) & (b >= lo)).any())

    reason, ends, starts, explained_old = [], [], [], []
    for vid, t, new, old in zip(ev[C.ID], ev[C.TIME], ev[C.ID_FRONT], ev["id_front_before"]):
        lo, hi = np.datetime64(t - w), np.datetime64(t + w)
        leaves = pd.notna(old) and old in last.index and last[old] <= t + w
        begins = pd.notna(new) and new in first.index and first[new] >= t - w
        r = ("ego" if hit(explain, vid, lo, hi) else "old" if hit(explain, old, lo, hi)
             else "new" if hit(explain, new, lo, hi) else "exit" if leaves else "unexplained")  # fmt: skip
        reason.append(r)
        ends.append(bool(leaves))
        starts.append(bool(begins))
        explained_old.append(leaves or any(hit(by_label, v, lo, hi) for v in (vid, old, new)))
    out = ev.assign(reason=reason, explained=[r != "unexplained" for r in reason], old_leader_ends=ends,
                    new_leader_starts=starts)  # fmt: skip
    by_lane_change = out["reason"].isin(("ego", "old", "new"))
    out["split"] = np.select(
        [
            by_lane_change.to_numpy(bool),
            (out["reason"] == "exit").to_numpy(bool),
            out["new_leader_starts"].to_numpy(bool),
        ],
        ["lane_change", "old_leader_end", "new_leader_start"],
        "unexplained",
    )
    if label_changes is not None:
        out["explained_old"] = explained_old
    return out


def leader_change_counts(changes: pd.DataFrame) -> dict[str, int]:
    """Count the leader changes of ``detect_leader_changes`` by the ANT definition and by split.

    Args:
        changes: Result of ``detect_leader_changes``.

    Returns:
        ``leader_changes`` (all), ``unexplained_ant`` (ANT definition: ``new_leader_start + unexplained``) and one
        count per split: ``lane_change``, ``old_leader_end``, ``new_leader_start``, ``unexplained``.
    """
    counts = {"leader_changes": len(changes), "unexplained_ant": int((~changes["explained"]).sum())}
    return counts | {split: int((changes["split"] == split).sum()) for split in LEADER_CHANGE_SPLITS}


def _intervals(
    events: pd.DataFrame | None, start: str, end: str
) -> dict[Any, tuple[npt.NDArray[Any], npt.NDArray[Any]]]:  # Any: vehicle ids, datetime arrays
    """Return ``id -> (starts, ends)`` of events as datetime arrays (empty for None or no rows)."""
    if events is None or not len(events):
        return {}
    a, b = pd.to_datetime(events[start]), pd.to_datetime(events[end])
    return {k: (a[g.index].to_numpy(), b[g.index].to_numpy()) for k, g in events.groupby(C.ID)}
