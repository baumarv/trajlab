# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Experimental: the API may change. Stitching of the I-24 MOTION fragments with the parameter set N2v3_K.

Main function: ``stitch_i24motion`` links the provider's fragments of one prepared window
(``trajlab.datasets.i24.run_i24motion_preparation``) into vehicles; ``compute_i24motion_bridges`` joins the fragments
of each vehicle with cubic Hermite bridges and ``detect_i24motion_low_speed_links`` flags the links whose tail ends
below 5 m/s (stitching in standing queues is not validated). ``trajlab.datasets.i24.run_i24motion`` runs them before
the pipeline when the preset says ``dataset: {stitching: experimental}``.

The cascade is the one of ``trajlab.processing.stitching`` (``StitchingStage``, the passes of ``cascaded_stitching``)
with I-24 values and four additions (``docs/datasets/i24_motion.md``):

* the overlap stage with an offset per camera hand-over (``dx + tau * v``, ``dy``), costs in sigma units;
* a speed gate of the gap stages (``gap_max_dv`` plus 0.25 m/s per second of gap), one gap stage per traffic state
  with its own acceleration envelope and lateral limits, and gaps of at most ``max_gap_sec`` (5 s);
* for free-flow tails the head start is predicted from the displacement of the tail's leader and follower in its
  lane over the gap (the neighbour prediction), where they run through the gap;
* the vehicle class as a cost term: a class mismatch adds one ``base_x_error_m``, only a length difference of
  ``CLASS_COST_MAX_DL_M`` or more rejects (cameras label one vehicle differently).

Studied on the 2022-11-22 development windows and left out: a lane rule (the lane of the fragment ends as a
pre-filter; it lowered recall by 0.3-3.4 points at equal precision in every state, because the lateral gates are
already below a lane width), and a joint assignment of the ends beyond 5 s (best precision 0.79-0.90 at recall
0.16-0.22).

The candidate pairs are searched over the sorted start times instead of the dense matrix of all tail-head pairs, and
the assignment runs per connected group of admissible pairs; gates and costs are the library's expressions, element
by element, so that the links are those of the dense pass.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from trajlab import conventions as C
from trajlab.datasets.i24.preparation import STATE_BANDS, compute_i24motion_traffic_state

# The passes of the library cascade, run stage by stage with the sparse candidate search above. These helpers are
# private to trajlab.processing; this experimental module runs them directly until they have public names.
from trajlab.processing.stitching.cascade import (
    _ADMISSIBLE_BELOW,
    _NO_LINK_COST,
    StitchingStage,
    _bridge_pair,
    _cascade_stage,
    _check_no_data_loss,
    _fragment_ends,
    _FragmentEnds,
    _join_fragments,
    _link_record,
    _overlap_cost_metre,
    _overlap_cost_sigma,
    _overlap_residuals,
    default_stages,
)

__all__ = [
    "CLASS_COST_MAX_DL_M",
    "LOW_SPEED_LINK_MPS",
    "STITCH_COLUMNS",
    "I24StitchParams",
    "I24Stitching",
    "compute_i24motion_bridges",
    "detect_i24motion_low_speed_links",
    "read_i24motion_stitch_params",
    "stitch_i24motion",
]

#: Parameter file of N2v3_K (package data): one set per direction, calibrated on 2022-11-22 (INCEPTION v1.0).
_PARAMS_FILE = Path(__file__).resolve().parent / "data" / "i24_stitching_n2v3_k.json"
#: A link is flagged ``low_speed_link`` if its tail ends below this speed [m/s] (slope over its last 1 s): the
#: ground truth of the hand-overs counts congested pairs only from 5 m/s, so links in standing queues are not
#: validated.
LOW_SPEED_LINK_MPS = 5.0


#: The class as a cost term: only a length difference of at least this [m] rejects a pair (a car against an
#: articulated lorry); on real candidate pairs 22-25 % differ by more than 0.6 m in length between two cameras.
CLASS_COST_MAX_DL_M = 4.0
#: Columns the stitching reads (all others are carried by ID afterwards), and the lane of each position.
STITCH_COLUMNS = (C.ID, C.TIME, C.POS_LON, C.POS_LAT, C.LENGTH, C.WIDTH, C.CLASS, "lane_pt")


@dataclass(frozen=True)
class I24StitchParams:
    """One parameter set of the I-24 cascade for one direction (``read_i24motion_stitch_params``).

    Attributes:
        max_overlap_sec: Longest time overlap [s] of the overlap stage.
        overlap_offsets: Offset per camera hand-over (``StitchingStage.overlap_offsets``: ``x_min``, ``x_max`` [m],
            ``dx`` [m], ``tau`` [s], ``dy`` [m]), subtracted from the overlap residual of pairs whose head starts
            in ``[x_min, x_max]``.
        sigma_x: ``(a, b)`` of the longitudinal spread of the overlap residual ``a + b v`` [m, s].
        sigma_y: Spread of the lateral overlap residual [m].
        sigma_v: ``(a, b)`` of the spread of the speed difference ``a + b v`` [m/s, -].
        gate_sigma_x: Longitudinal overlap gate [sigma_x].
        gate_sigma_y: Lateral overlap gate [sigma_y].
        ambiguity_sigma: An overlap pair is ambiguous (not linked) if an alternative lies within this many sigma.
        dim_sigmas: Spread [m] of the dimension differences of one vehicle per column (empty: no dimension term).
        dim_gate_sigma: Gate of the dimension differences [sigma].
        max_gap_sec: Longest gap [s] of the gap stages.
        envelopes: Acceleration envelope [m/s^2] of the gap stages per traffic state of the tail.
        lateral: ``(base, per second, maximum)`` of the lateral motion over a gap [m, m/s, m] per traffic state.
        gap_ambiguity_margin: Ambiguity margin of the gap stages [m].
        gap_base_x_m: Longitudinal tolerance of the gap stages [m].
        offsets_for_gaps: Apply the hand-over offsets also to gap pairs whose head starts in an offset zone.
        field_prediction: Predict the head start from the displacement of the tail's leader and follower in its lane
            over the gap, where they run through it, instead of the tail's own speed.
        field_sigma: ``(a, b)``: longitudinal tolerance ``a + b * gap`` [m, m/s] around the neighbour prediction; it
            replaces the acceleration envelope for those pairs.
        field_states: Traffic states of the tail in which the neighbour prediction applies.
        gap_max_dv: Speed gate of the gap stages [m/s] (plus 0.25 m/s per second of gap); None: none.
        class_cost: The class as a cost term instead of a gate (``CLASS_COST_MAX_DL_M``).
        bridge_trim_s: Time [s] trimmed at both fragment ends of a joint by ``compute_i24motion_bridges``.
    """

    max_overlap_sec: float
    overlap_offsets: tuple[Mapping[str, float], ...]
    sigma_x: tuple[float, float]
    sigma_y: float
    sigma_v: tuple[float, float]
    gate_sigma_x: float
    gate_sigma_y: float
    ambiguity_sigma: float
    dim_sigmas: Mapping[str, float]
    dim_gate_sigma: float
    max_gap_sec: float
    envelopes: Mapping[str, float]
    lateral: Mapping[str, tuple[float, float, float]]
    gap_ambiguity_margin: float
    gap_base_x_m: float
    offsets_for_gaps: bool
    field_prediction: bool
    field_sigma: tuple[float, float]
    field_states: tuple[str, ...]
    gap_max_dv: float | None
    class_cost: bool
    bridge_trim_s: float

    def to_json(self) -> str:
        """Return the parameter set as JSON (the form of one direction in the parameter file).

        Returns:
            The JSON text.
        """
        d = asdict(self)
        d["overlap_offsets"] = [dict(z) for z in self.overlap_offsets]
        return json.dumps(d, indent=1, default=float)


def read_i24motion_stitch_params(direction: int, path: Path | str | None = None) -> I24StitchParams:
    """Read the parameter set of one direction from a parameter file.

    Args:
        direction: +1 (EB) or -1 (WB).
        path: Parameter file (``{"eb": {...}, "wb": {...}}``, the fields of ``I24StitchParams``); None: the shipped
            set N2v3_K (calibrated on INCEPTION v1.0, 2022-11-22).

    Returns:
        The parameter set.

    Raises:
        ValueError: If ``direction`` is not +1 or -1.
    """
    if direction not in (1, -1):
        raise ValueError(f"direction must be +1 (EB) or -1 (WB), got {direction!r}")
    d = json.loads(Path(path or _PARAMS_FILE).read_text(encoding="utf-8"))["eb" if direction > 0 else "wb"]
    return I24StitchParams(
        max_overlap_sec=d["max_overlap_sec"],
        overlap_offsets=tuple(d["overlap_offsets"]),
        sigma_x=tuple(d["sigma_x"]),
        sigma_y=d["sigma_y"],
        sigma_v=tuple(d["sigma_v"]),
        gate_sigma_x=d["gate_sigma_x"],
        gate_sigma_y=d["gate_sigma_y"],
        ambiguity_sigma=d["ambiguity_sigma"],
        dim_sigmas=d["dim_sigmas"],
        dim_gate_sigma=d["dim_gate_sigma"],
        max_gap_sec=d["max_gap_sec"],
        envelopes=d["envelopes"],
        lateral={s: tuple(v) for s, v in d["lateral"].items()},
        gap_ambiguity_margin=d["gap_ambiguity_margin"],
        gap_base_x_m=d["gap_base_x_m"],
        offsets_for_gaps=d["offsets_for_gaps"],
        field_prediction=d["field_prediction"],
        field_sigma=tuple(d["field_sigma"]),
        field_states=tuple(d["field_states"]),
        gap_max_dv=d["gap_max_dv"],
        class_cost=d["class_cost"],
        bridge_trim_s=d["bridge_trim_s"],
    )


@dataclass
class I24Stitching:
    """Result of ``stitch_i24motion``.

    Attributes:
        positions: The prepared positions with the stitched vehicle in ``id`` and the provider fragment in
            ``fragment_id``, sorted by ``[id, datum]``.
        links: One row per assigned pair of every stage (the records of the library cascade: ``tail``, ``head``,
            ``cost``, ``linked``, ``ambiguous``, the residuals) with ``stage`` (0 = overlap stage).
    """

    positions: pd.DataFrame
    links: pd.DataFrame


def stitch_i24motion(prepared: pd.DataFrame, params: I24StitchParams | None = None) -> I24Stitching:
    """Link the provider fragments of one prepared window into vehicles (experimental).

    The stages: the overlap stage, then the gap stages of the library's default cascade up to ``max_gap_sec``, one
    copy per traffic state of the tail (``STATE_BANDS``) with its envelope and lateral limits. Per stage: the end
    states of the fragments, the costs of the admissible tail-head pairs, the one-to-one assignment with the
    ambiguity check and the join, as ``trajlab.processing.stitching.stitch_trajectories``.

    Args:
        prepared: Prepared positions of one direction (``run_i24motion_preparation(...).positions``) with the columns
            ``STITCH_COLUMNS`` and ``attrs["direction"]``; not modified.
        params: Parameter set; None: the shipped N2v3_K of the direction.

    Returns:
        The stitched positions and the link records.
    """
    if params is None:
        params = read_i24motion_stitch_params(prepared.attrs["direction"])
    links: list[dict[str, Any]] = []
    stitched = _run_cascade(prepared[list(STITCH_COLUMNS)], _stages(params), params, links)
    vehicle = stitched.groupby("fragment_id")[C.ID].first()
    out = prepared.assign(fragment_id=prepared[C.ID], **{C.ID: prepared[C.ID].map(vehicle).to_numpy()})
    out = out.sort_values([C.ID, C.TIME], kind="stable").reset_index(drop=True)
    return I24Stitching(positions=out, links=pd.DataFrame(links))


def detect_i24motion_low_speed_links(stitched: pd.DataFrame) -> pd.DataFrame:
    """Flag the links whose tail ends below ``LOW_SPEED_LINK_MPS``: stitching in standing queues is not validated.

    A link is a pair of consecutive provider fragments of one vehicle; the tail speed is the slope of ``pos_lon``
    over the last 1 s of the tail fragment.

    Args:
        stitched: ``stitch_i24motion(...).positions`` (``id``, ``fragment_id``, ``datum``, ``pos_lon``).

    Returns:
        One row per link: ``tail`` (fragment), ``id`` (vehicle), ``tail_speed`` [m/s] and ``low_speed_link``.
    """
    d = stitched.sort_values([C.ID, C.TIME])
    t = (d[C.TIME] - d[C.TIME].min()).dt.total_seconds()
    d = d.assign(_t=t)
    g = d.groupby("fragment_id")
    f = pd.DataFrame({"veh": g[C.ID].first(), "t0": g["_t"].min(), "t1": g["_t"].max(), "x1": g[C.POS_LON].last()})
    last = d[d["_t"] >= d["fragment_id"].map(f["t1"]) - 1.0].groupby("fragment_id")
    f["v1"] = (last[C.POS_LON].last() - last[C.POS_LON].first()) / (last["_t"].max() - last["_t"].min()).where(
        lambda x: x > 0
    )
    f = f.sort_values(["veh", "t0"])
    is_tail = f.groupby("veh")["t0"].shift(-1).notna()
    tails = f[is_tail]
    return pd.DataFrame(
        {
            "tail": tails.index.to_numpy(),
            C.ID: tails["veh"].to_numpy(),
            "tail_speed": tails["v1"].to_numpy(),
            "low_speed_link": (tails["v1"] < LOW_SPEED_LINK_MPS).to_numpy(),
        }
    )


def _stages(params: I24StitchParams) -> list[StitchingStage]:
    """Return the cascade of a parameter set: the overlap stage, then the gap stages per traffic state."""
    offsets = [dict(z) for z in params.overlap_offsets] or None
    stage_0 = StitchingStage(
        max_gap_sec=1e-6,
        max_overlap_sec=params.max_overlap_sec,
        overlap_offsets=offsets,
        overlap_sigma_x=params.sigma_x,
        overlap_sigma_y=params.sigma_y,
        overlap_sigma_v=params.sigma_v,
        overlap_gate_sigma_x=params.gate_sigma_x,
        overlap_gate_sigma_y=params.gate_sigma_y,
        base_x_error_m=1.0,
        speed_weight=1.0,
        max_dv_m_per_s=4.0,
        max_len_error_m=CLASS_COST_MAX_DL_M if params.class_cost else 3.0,
        state_window_sec=1.0,
        ambiguity_margin=params.ambiguity_sigma,
        dim_sigmas=dict(params.dim_sigmas),
        dim_gate_sigma=params.dim_gate_sigma,
    )
    stages = [stage_0]
    bases, cap = [], params.max_gap_sec
    for base in default_stages():
        if base["max_gap_sec"] <= cap + 1e-9:
            bases.append(base)
        elif not bases or bases[-1]["max_gap_sec"] < cap - 1e-9:
            bases.append({**base, "max_gap_sec": cap})  # the next default stage, cut at the gap limit
            break
    for base in bases:
        for lo, hi, state in STATE_BANDS:
            b, per_s, cap = params.lateral[state]
            stages.append(
                StitchingStage(
                    # the default stages are float-valued dicts; mypy cannot match their keys to the fields
                    **cast(
                        "dict[str, Any]",
                        {
                            **{k: v for k, v in base.items() if k != "max_len_error_m"},
                            "base_x_error_m": params.gap_base_x_m,
                            "max_accel_x": params.envelopes[state],
                            "max_decel_x": params.envelopes[state],
                            "base_y_error_m": b,
                            "max_vy_m_per_s": per_s,
                            "absolute_max_lateral_m": cap,
                        },
                    ),
                    tail_speed_range=(lo, hi),
                    max_dv_m_per_s=params.gap_max_dv if params.gap_max_dv is not None else np.inf,
                    max_len_error_m=CLASS_COST_MAX_DL_M if params.class_cost else base["max_len_error_m"],
                    ambiguity_margin=params.gap_ambiguity_margin,
                    dim_sigmas=dict(params.dim_sigmas),
                    dim_gate_sigma=params.dim_gate_sigma,
                    overlap_offsets=offsets,
                    offsets_for_gaps=offsets is not None and params.offsets_for_gaps,
                )
            )
    return stages


#: Half width [s] of the snapshot in which the leader and follower of a tail end are searched (25 Hz samples).
_SNAPSHOT_S = 0.06


class _Tracks:
    """Positions of the vehicles of one pass for lookups at given times (``df`` sorted by ``[id, datum]``).

    Args:
        df: Positions with ``id``, ``t_sec`` [s], ``pos_lon``, ``pos_lat`` [m] and optionally ``lane_pt``.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self.ids = df[C.ID].to_numpy()
        self.t = df["t_sec"].to_numpy(dtype=float)
        self.x = df[C.POS_LON].to_numpy(dtype=float)
        self.y = df[C.POS_LAT].to_numpy(dtype=float)
        self.lane = df["lane_pt"].to_numpy() if "lane_pt" in df else np.zeros(len(df), dtype=np.int8)
        self.starts = np.flatnonzero(np.r_[True, self.ids[1:] != self.ids[:-1]])
        self.stops = np.r_[self.starts[1:], len(self.ids)]
        self.vidx = {v: k for k, v in enumerate(self.ids[self.starts])}
        rank = np.repeat(np.arange(len(self.starts)), self.stops - self.starts)
        self.key = rank * 1e5 + self.t
        self.by_time = np.argsort(self.t, kind="stable")
        self.t_sorted = self.t[self.by_time]

    def x_at(self, vehicles: np.ndarray, tq: np.ndarray) -> np.ndarray:
        """Return ``pos_lon`` of each vehicle index at ``tq`` (linear between samples), NaN outside its track.

        Args:
            vehicles: Vehicle index per query (-1: none).
            tq: Query time per vehicle [s].

        Returns:
            ``pos_lon`` [m] per query, NaN for no vehicle or a time outside its track.
        """
        out = np.full(len(tq), np.nan)
        ok = vehicles >= 0
        if not ok.any():
            return out
        v, q = vehicles[ok], tq[ok]
        k = np.searchsorted(self.key, v * 1e5 + q, side="right")
        lo, hi = k - 1, k
        st, sp = self.starts[v], self.stops[v]
        inside = (lo >= st) & (hi < sp)
        x = np.full(len(q), np.nan)
        li, hii = lo[inside], hi[inside]
        w = (q[inside] - self.t[li]) / np.maximum(self.t[hii] - self.t[li], 1e-9)
        x[inside] = self.x[li] + w * (self.x[hii] - self.x[li])
        last = (lo == sp - 1) & (lo >= st)
        at_end = last & (self.t[np.clip(lo, 0, len(self.t) - 1)] == q)
        x[at_end] = self.x[lo[at_end]]
        out[ok] = x
        return out

    def neighbours(
        self, tail_ids: Any, t_end: np.ndarray, x_end: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:  # Any: ids
        """Return the vehicle indices of the leader and follower of each tail in its lane at its end (-1: none).

        Args:
            tail_ids: Vehicle ID of each tail.
            t_end: End time of each tail [s].
            x_end: End ``pos_lon`` of each tail [m].

        Returns:
            Vehicle index of the leader and of the follower of each tail, -1 where there is none.
        """
        lead = np.full(len(tail_ids), -1)
        foll = np.full(len(tail_ids), -1)
        for n, (tid, te, xe) in enumerate(zip(tail_ids, t_end, x_end)):
            a = np.searchsorted(self.t_sorted, te - _SNAPSHOT_S)
            b = np.searchsorted(self.t_sorted, te + _SNAPSHOT_S, side="right")
            rows = self.by_time[a:b]
            lane = self.lane[self.stops[self.vidx[tid]] - 1]
            rows = rows[(self.lane[rows] == lane) & (self.ids[rows] != tid)]
            if not len(rows):
                continue
            dx = self.x[rows] - xe
            ahead, behind = dx > 0, dx < 0
            if ahead.any():
                lead[n] = self.vidx[self.ids[rows[ahead][np.argmin(dx[ahead])]]]
            if behind.any():
                foll[n] = self.vidx[self.ids[rows[behind][np.argmax(dx[behind])]]]
        return lead, foll


def _run_cascade(
    df: pd.DataFrame,
    stages: Sequence[StitchingStage],
    params: I24StitchParams,
    links_out: list[dict[str, Any]],
) -> pd.DataFrame:
    """Run the stages one pass after the other; ``df`` sorted by ``[id, datum]`` with merged IDs and ``fragment_id``."""
    cur = df.copy()
    cur.attrs = {}  # pandas deep-copies attrs on every operation of the passes; restored at the end
    if "fragment_id" not in cur.columns:
        cur["fragment_id"] = cur[C.ID]
    if C.CLASS in cur.columns:
        # plain strings: the class comparisons of every pass then run on numpy, not on the arrow string array
        cur[C.CLASS] = cur[C.CLASS].astype(object)
    for k, params_k in enumerate(stages):
        stage = _cascade_stage(params_k, None, None)
        stage_links: list[dict[str, Any]] = []
        cur = _stitch_pass(cur, stage, params, stage_links)
        links_out.extend({**rec, "stage": k} for rec in stage_links)
    cur.attrs = df.attrs
    return cur


def _stitch_pass(
    df: pd.DataFrame, stage: StitchingStage, params: I24StitchParams, links_out: list[dict[str, Any]]
) -> pd.DataFrame:
    """One pass of ``stitch_trajectories`` with the sparse candidate search and the I-24 additions."""
    original_len = len(df)
    df = _sort(df).copy()
    df["t_sec"] = (df[C.TIME] - df[C.TIME].min()).dt.total_seconds()
    if params.class_cost and C.CLASS in df.columns:
        # the class as a cost term: the gates see no class ("unknown" passes), the cost term reads the class kept aside
        df["_class"] = df[C.CLASS]
        df[C.CLASS] = "unknown"
    ends = _fragment_ends(df, C.ID, stage)
    if ends is None:
        return _sort(df.drop(columns=["t_sec"]))
    tracks = _Tracks(df) if params.field_prediction else None
    rows, cols, costs, resid = _sparse_pair_costs(ends, stage, True, params, tracks)
    if params.class_cost and C.CLASS in df.columns and len(rows):
        cls = df.groupby(C.ID)["_class"]
        c_tail, c_head = (
            cls.last().reindex(ends.tail_ids).to_numpy(),
            cls.first().reindex(ends.head_ids).to_numpy(),
        )
        costs = costs + stage.base_x_error_m * (c_tail[rows] != c_head[cols])
    edges = _assign_sparse(rows, cols, costs, resid, ends, stage, links_out)
    _join_fragments(df, C.ID, edges)
    _check_no_data_loss(original_len, len(df))
    if "_class" in df.columns:
        df[C.CLASS] = df.pop("_class")
    return _sort(df.drop(columns=["t_sec"]))


def _sort(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by ``[id, datum]`` as ``stitch_trajectories`` does, with ``np.lexsort`` on the int64 keys.

    pandas sorts on two keys with a stable lexicographic sort of the factorised keys, so a stable ``np.lexsort`` of
    the IDs and the time stamps (ns) gives the same order, ties included, without factorising.
    """
    order = np.lexsort((df[C.TIME].to_numpy().view(np.int64), df[C.ID].to_numpy()))
    return df.iloc[order]


def _candidate_pairs(ends: _FragmentEnds, stage: StitchingStage) -> tuple[np.ndarray, np.ndarray]:
    """Return all (tail row, head column) with the head start in ``(-max_overlap_sec, max_gap_sec]`` of the tail end.

    Tails outside ``tail_speed_range`` are left out; the window is searched with a slack of 1 microsecond and the exact
    conditions are applied by the caller. Pairs sorted by tail, then head.
    """
    order = np.argsort(ends.t_in, kind="stable")
    t_sorted = ends.t_in[order]
    lo_s = stage.max_overlap_sec if stage.max_overlap_sec > 0 else 0.0
    rows = np.arange(len(ends.t_out))
    if stage.tail_speed_range is not None:
        v_lo, v_hi = stage.tail_speed_range
        rows = rows[(v_lo <= ends.vx_out) & (ends.vx_out < v_hi)]
    a = np.searchsorted(t_sorted, ends.t_out[rows] - lo_s - 1e-6, side="left")
    b = np.searchsorted(t_sorted, ends.t_out[rows] + stage.max_gap_sec + 1e-6, side="right")
    n = np.maximum(b - a, 0)
    r = np.repeat(rows, n)
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    c = order[np.repeat(a, n) + offs]
    key = np.lexsort((c, r))
    return r[key], c[key]


def _sparse_pair_costs(
    ends: _FragmentEnds,
    stage: StitchingStage,
    keep_gap_residuals: bool,
    params: I24StitchParams,
    tracks: _Tracks | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, int], tuple[float, float, float, float]]]:
    """Return the admissible pairs (tail rows, head columns, costs) and residuals, as ``_pair_costs`` would.

    Vectorised over all candidate pairs (``_candidate_pairs``); every gate and cost is the library's expression,
    evaluated elementwise in the same order, so the costs are the same to the last bit. Overlap pairs are first
    checked against bounds of their residuals (``_overlap_rejected_pairs``) and only the possible ones go through the
    library's per-pair residuals. With ``tracks`` (neighbour prediction), the head start of a gap pair is predicted
    from the displacement of the tail's leader and follower.
    """
    r, c = _candidate_pairs(ends, stage)
    dt = ends.t_in[c] - ends.t_out[r]
    resid: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    out_r: list[int] = []
    out_c: list[int] = []
    out_v: list[float] = []
    if stage.max_overlap_sec > 0:
        ov = (dt <= 0) & (dt > -stage.max_overlap_sec)
        ov &= ~((ends.t_last_in[c] <= ends.t_out[r]) | (ends.t_in[c] <= ends.t_first_out[r]))
        ro, co, do = r[ov], c[ov], dt[ov]
        bounds = _overlap_bounds(ends, stage)
        possible = ~_overlap_rejected_pairs(ro, co, ends, stage, bounds)
        for i, j, d in zip(ro[possible].tolist(), co[possible].tolist(), do[possible].tolist()):
            residuals = _overlap_residuals(i, j, ends, stage)
            if residuals is None:
                continue
            dx_o, dy_o = residuals
            if stage.overlap_sigma_x is not None:
                cost = _overlap_cost_sigma(i, j, dx_o, dy_o, ends, stage)
            else:
                cost = _overlap_cost_metre(i, j, dx_o, dy_o, ends, stage)
            if cost is None:
                continue
            out_r.append(i)
            out_c.append(j)
            out_v.append(cost)
            resid[(i, j)] = (float(d), dx_o, dy_o, float(ends.vx_in[j] - ends.vx_out[i]))
    gap = (dt > 0) & (dt <= stage.max_gap_sec)
    rg, cg, dtg = r[gap], c[gap], dt[gap]
    x_field = None
    if tracks is not None and len(rg):
        lead, foll = tracks.neighbours(ends.tail_ids, ends.t_out, ends.x_out)
        t_head = ends.t_in[cg]
        xl_h, xf_h = tracks.x_at(lead[rg], t_head), tracks.x_at(foll[rg], t_head)
        t_tail = ends.t_out[rg]
        disp = np.vstack([xl_h - tracks.x_at(lead[rg], t_tail), xf_h - tracks.x_at(foll[rg], t_tail)])
        n_ok = np.isfinite(disp).sum(axis=0)
        mean_disp = np.where(n_ok > 0, np.nansum(disp, axis=0) / np.maximum(n_ok, 1), np.nan)
        x_field = ends.x_out[rg] + mean_disp
        x_field[~np.isin(compute_i24motion_traffic_state(ends.vx_out[rg]), params.field_states)] = np.nan
    ok, error, x_pred, y_pred = _gap_pairs(rg, cg, dtg, ends, stage, x_field, params.field_sigma)
    rows = np.r_[np.asarray(out_r, dtype=np.int64), rg[ok]]
    cols = np.r_[np.asarray(out_c, dtype=np.int64), cg[ok]]
    costs = np.r_[np.asarray(out_v, dtype=float), error[ok]]
    if keep_gap_residuals:
        dx = ends.x_in[cg] - x_pred
        dy = ends.y_in[cg] - y_pred
        dv = ends.vx_in[cg] - ends.vx_out[rg]
        for k in np.flatnonzero(ok).tolist():
            resid[(int(rg[k]), int(cg[k]))] = (float(dtg[k]), float(dx[k]), float(dy[k]), float(dv[k]))
    keep = costs < _ADMISSIBLE_BELOW
    return rows[keep], cols[keep], costs[keep], resid


def _gap_pairs(
    r: np.ndarray,
    c: np.ndarray,
    dt: np.ndarray,
    ends: _FragmentEnds,
    stage: StitchingStage,
    x_field: np.ndarray | None,
    field_sigma: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return gates, costs and predictions of the gap pairs (``_gap_prediction`` and ``_gap_gates_and_error``).

    The same expressions elementwise over all pairs (tail values indexed by ``r``, head values by ``c``); where the
    neighbour prediction ``x_field`` is finite, it replaces the prediction from the tail's own speed and its tolerance
    ``field_sigma`` replaces the acceleration envelope.
    """
    x_out, y_out, vx_out, vy_out = ends.x_out[r], ends.y_out[r], ends.vx_out[r], ends.vy_out[r]
    x_h, y_h = ends.x_in[c], ends.y_in[c]
    x_pred = x_out + vx_out * dt
    y_pred = y_out + vy_out * dt
    if stage.offsets_for_gaps and stage.overlap_offsets:
        for z in stage.overlap_offsets:
            m_z = (x_h >= z["x_min"]) & (x_h <= z["x_max"])
            x_pred = np.where(m_z, x_pred + z.get("dx", 0.0) + z.get("tau", 0.0) * vx_out, x_pred)
            y_pred = np.where(m_z, y_pred + z.get("dy", 0.0), y_pred)
    field = None
    if x_field is not None:
        field = np.isfinite(x_field)
        x_pred = np.where(field, x_field, x_pred)
    dx_pred = np.abs(x_pred - x_h)
    dy_pred = np.abs(y_pred - y_h)
    dx_signed = x_h - x_out
    dx_actual = np.abs(dx_signed)
    dy_actual = np.abs(y_h - y_out)
    dl = np.abs(ends.l_out[r] - ends.l_in[c])
    dv = np.abs(vx_out - ends.vx_in[c])
    x_min_possible = x_pred - 0.5 * stage.max_decel_x * (dt**2) - stage.base_x_error_m
    x_max_possible = x_pred + 0.5 * stage.max_accel_x * (dt**2) + stage.base_x_error_m
    valid_x_bounds = (x_h >= x_min_possible) & (x_h <= x_max_possible)
    if field is not None:
        a_f, b_f = field_sigma
        valid_x_bounds = np.where(field, dx_pred <= a_f + b_f * dt, valid_x_bounds)
    dynamic_max_y = stage.base_y_error_m + stage.max_vy_m_per_s * dt
    dynamic_max_dy_from_dx = stage.base_y_error_m + stage.max_lateral_ratio * dx_actual
    forward_motion = dx_signed >= -stage.base_x_error_m
    c_out, c_h = ends.c_out[r], ends.c_in[c]
    class_match = (c_out == c_h) | (c_out == "unknown") | (c_h == "unknown")
    acceptable = (
        forward_motion
        & valid_x_bounds
        & (dx_actual <= stage.max_search_distance_m)
        & (dy_pred < dynamic_max_y)
        & (dy_actual < dynamic_max_dy_from_dx)
        & (dy_actual < stage.absolute_max_lateral_m)
        & (dl < stage.max_len_error_m)
        & (dv <= stage.max_dv_m_per_s + stage.max_dv_growth_m_per_s2 * dt)
        & class_match
    )
    dim_cost2: float | np.ndarray = 0.0
    if ends.d_sig is not None:
        zd = np.nan_to_num(np.abs(ends.d_in[c] - ends.d_out[r]) / ends.d_sig, nan=0.0)  # type: ignore[index]
        acceptable &= ~(zd > stage.dim_gate_sigma).any(axis=1)
        dim_cost2 = (stage.base_x_error_m**2) * (zd**2).sum(axis=1)
    dl_norm = (dl / stage.max_len_error_m) * stage.base_x_error_m if stage.max_len_error_m > 0 else dl
    dv_norm = (dv / stage.dv_norm_m_per_s) * stage.base_x_error_m if stage.dv_norm_m_per_s > 0 else dv
    error = np.sqrt(
        dx_pred**2
        + (stage.y_weight * dy_pred) ** 2
        + (stage.len_weight * dl_norm) ** 2
        + (stage.speed_weight * dv_norm) ** 2
        + dim_cost2
    )
    return np.asarray(acceptable, dtype=bool), error, x_pred, y_pred


def _overlap_rejected_pairs(
    r: np.ndarray, c: np.ndarray, ends: _FragmentEnds, stage: StitchingStage, bounds: dict[str, np.ndarray]
) -> np.ndarray:
    """``_overlap_rejected`` for many pairs at once (tail rows ``r``, head columns ``c``)."""
    tb, hb = bounds["tail"][r], bounds["head"][c]
    off_x = np.zeros(len(r))
    off_y = np.zeros(len(r))
    done = np.zeros(len(r), dtype=bool)
    x_h, v = ends.x_in[c], ends.vx_out[r]
    for z in stage.overlap_offsets or ():
        m = ~done & (z["x_min"] <= x_h) & (x_h <= z["x_max"])
        off_x[m] = z.get("dx", 0.0) + z.get("tau", 0.0) * v[m]
        off_y[m] = z.get("dy", 0.0)
        done |= m
    if stage.overlap_sigma_x is not None:
        gx = stage.overlap_gate_sigma_x * (stage.overlap_sigma_x[0] + stage.overlap_sigma_x[1] * np.abs(v))
        gy = stage.overlap_gate_sigma_y * (stage.overlap_sigma_y if stage.overlap_sigma_y is not None else 0.25)
    else:
        gx, gy = stage.overlap_max_dx_m, stage.overlap_max_dy_m
    lo_x, hi_x = hb[:, 0] - tb[:, 1] - off_x, hb[:, 1] - tb[:, 0] - off_x
    lo_y, hi_y = hb[:, 2] - tb[:, 3] - off_y, hb[:, 3] - tb[:, 2] - off_y
    gx_s, gy_s = gx + _BOUND_SLACK_M, gy + _BOUND_SLACK_M
    rejected: np.ndarray = (lo_x > gx_s) | (hi_x < -gx_s) | (lo_y > gy_s) | (hi_y < -gy_s)
    return rejected


#: Safety margin [m] of the overlap bounds against rounding in the interpolation and the median.
_BOUND_SLACK_M = 1e-6


def _overlap_bounds(ends: _FragmentEnds, stage: StitchingStage) -> dict[str, np.ndarray]:
    """Return the ranges of ``pos_lon`` / ``pos_lat`` over the last (tails) and first (heads) part of each fragment.

    A tail's samples inside an overlap lie in its last ``max_overlap_sec``; the head values interpolated at them lie
    between head samples of its first ``max_overlap_sec`` plus one sample (1 s added). So every difference of the
    overlap residual, and its median, lies between ``head min - tail max`` and ``head max - tail min``.
    """
    w = stage.max_overlap_sec

    def ranges(ids: Any, last: bool) -> np.ndarray:  # Any: ID array
        out = np.empty((len(ids), 4))
        for k, fid in enumerate(ids):
            t, x, y = ends.samples[fid]
            m = t >= t[-1] - w if last else t <= t[0] + w + 1.0
            out[k] = (x[m].min(), x[m].max(), y[m].min(), y[m].max())
        return out

    return {"tail": ranges(ends.tail_ids, True), "head": ranges(ends.head_ids, False)}


def _assign_sparse(
    rows: np.ndarray,
    cols: np.ndarray,
    costs: np.ndarray,
    resid: dict[tuple[int, int], tuple[float, float, float, float]],
    ends: _FragmentEnds,
    stage: StitchingStage,
    links_out: list[dict[str, Any]] | None,
) -> list[tuple[Any, Any]]:
    """The assignment of ``_assign_pairs`` per connected group of admissible pairs (minimum-cost maximum matching)."""
    if not len(rows):
        return []
    n_t, n_h = len(ends.t_out), len(ends.t_in)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols + n_t)), shape=(n_t + n_h, n_t + n_h))
    _, label = connected_components(graph, directed=False)
    comp = label[rows]
    by_comp = pd.Series(np.arange(len(rows))).groupby(comp).indices
    assigned = []
    for idx in by_comp.values():
        r_u, r_inv = np.unique(rows[idx], return_inverse=True)
        c_u, c_inv = np.unique(cols[idx], return_inverse=True)
        sub = np.full((len(r_u), len(c_u)), _NO_LINK_COST)
        sub[r_inv, c_inv] = costs[idx]
        ri, ci = linear_sum_assignment(sub)
        for a, b in zip(ri, ci):
            if sub[a, b] < _ADMISSIBLE_BELOW:
                assigned.append((int(r_u[a]), int(c_u[b]), float(sub[a, b])))
    assigned.sort()
    # alternatives in the order of the dense version: the row's admissible heads by column, then the column's tails
    order_rc = np.lexsort((cols, rows))
    row_groups = pd.Series(order_rc).groupby(rows[order_rc]).apply(np.asarray).to_dict()
    order_cr = np.lexsort((rows, cols))
    col_groups = pd.Series(order_cr).groupby(cols[order_cr]).apply(np.asarray).to_dict()
    edges = []
    for r, c, cost in assigned:
        in_row = row_groups[r]
        in_col = col_groups[c]
        alt = np.r_[costs[in_row[cols[in_row] != c]], costs[in_col[rows[in_col] != r]]]
        margin = stage.ambiguity_margin
        ambiguous = bool(margin is not None and alt.size and (alt < cost + margin).any())
        if not ambiguous:
            edges.append((ends.tail_ids[r], ends.head_ids[c]))
        if links_out is not None:
            links_out.append(_link_record(r, c, cost, alt, ambiguous, resid, ends, stage.base_x_error_m))
    return edges


def compute_i24motion_bridges(
    stitched: pd.DataFrame, *, trim_s: float = 1.5, fit_s: float = 0.5, max_bridge_s: float = 4.0
) -> pd.DataFrame:
    """Join the fragments of every stitched vehicle with cubic Hermite bridges (C1 at both joints).

    The joint of ``trajlab.processing.stitching.bridge_joints``: ``trim_s`` is dropped at both fragment ends of a joint
    (the provider's positions settle there), the end states are fitted over ``fit_s`` and the gap is filled on the
    25-Hz grid. Vehicles of a single fragment are passed through as one block, so that the result is that of
    ``bridge_joints`` at a fraction of its time.

    Args:
        stitched: ``stitch_i24motion(...).positions`` (``fragment_id``); a frame without links passes unchanged.
        trim_s: Time [s] dropped at both fragment ends of a joint (``I24StitchParams.bridge_trim_s``).
        fit_s: Window [s] of the end-state fits.
        max_bridge_s: Longest gap [s] that is bridged.

    Returns:
        ``stitched`` sorted by ``[id, datum]`` with the bridge rows, ``is_bridge`` and ``stitch_joint`` (first row of
        each bridge).
    """
    attrs = stitched.attrs
    d = stitched.sort_values([C.ID, C.TIME]).copy()
    # without attrs: pandas deep-copies them on every concat and selection of the per-vehicle loop (most of its time)
    d.attrs = {}
    d["is_bridge"] = False
    step = d.groupby("fragment_id")[C.TIME].diff().dt.total_seconds().median()
    rate_hz = 1.0 / step if step and step > 0 else 25.0
    n_frag = d.groupby(C.ID)["fragment_id"].transform("nunique").to_numpy()
    out = [d[n_frag == 1]]
    for _, veh in d[n_frag > 1].groupby(C.ID, sort=False):
        frags = [g for _, g in veh.groupby("fragment_id", sort=False)]
        frags.sort(key=lambda g: g[C.TIME].iloc[0])
        track = frags[0]
        for head in frags[1:]:
            track, _ = _bridge_pair(track, head, trim_s, fit_s, rate_hz, max_bridge_s)
        out.append(track)
    res: pd.DataFrame = pd.concat(out).sort_values([C.ID, C.TIME]).reset_index(drop=True)
    new_run = res["is_bridge"] & ~res.groupby(C.ID)["is_bridge"].shift(fill_value=False)
    res["stitch_joint"] = new_run.astype(bool)
    res.attrs = attrs
    return res
