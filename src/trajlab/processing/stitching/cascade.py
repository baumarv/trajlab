# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Stitch fragmented tracks, bridge the joints and re-grid the tracks (page 04 of the pipeline steps 01-10).

``stitch_trajectories`` links the end of one fragment to the start of another by one-to-one bipartite matching with
a constant-velocity prediction (after the fragment association of Wang et al. 2023), with the gates and cost weights
of one pass in a ``StitchingStage``; ``cascaded_stitching`` runs it in stages with progressively looser gates.
``bridge_joints`` fills the joints of stitched vehicles with cubic Hermite curves, and ``impute_trajectories``
re-grids every track to a regular frame rate and fills short gaps. ``stitch_fragments`` is the entry function of the
stitching (the cascade with the stages of the preset ``drone_hgv_paper``, ``PAPER_STAGES``, then the joint bridges);
``impute_trajectories`` is the entry function of the imputation.

``pos_lon`` [m] runs along the travel direction, ``pos_lat`` [m] to the left.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.processing.surroundings.resampling import _from_ns, _to_ns
from trajlab.typing import FloatArray, TrackFrame

logger = logging.getLogger(__name__)

#: Cost of an inadmissible tail-head pair in the assignment matrix (never chosen over an admissible one).
_NO_LINK_COST = 1e9
#: Pairs with a cost below this are admissible (between the largest real cost and ``_NO_LINK_COST``).
_ADMISSIBLE_BELOW = 1e8
#: Fragment-end samples of the velocity estimate without ``state_window_sec`` (last / first 5 samples).
_END_SAMPLES = 5


@dataclass(frozen=True)
class StitchingStage:
    """Gates and cost weights of one stitching pass (``stitch_trajectories``; one entry of ``stitching.stages``).

    The cost of a gap pair is ``sqrt(dx_pred^2 + (y_weight dy_pred)^2 + (len_weight dl)^2 + (speed_weight dv)^2)``
    [m] plus the dimension terms of ``dim_sigmas``. ``len_weight`` and ``speed_weight`` add two soft terms on top of
    the position-only error (both 0.0 by default): the vehicle-length difference between the two fragments
    (near-noise-free on some datasets, e.g. DLR Highway Traffic, and thus a strong identity discriminator beyond the
    hard gate ``max_len_error_m``) and the difference between the tail's projected velocity and the head's own
    observed velocity (catches implausible speed jumps inside the kinematic envelope). ``dl`` and ``dv`` are
    normalised to a metre-equivalent scale (``dl`` relative to ``max_len_error_m``, ``dv`` relative to
    ``dv_norm_m_per_s``, both then in units of ``base_x_error_m``), so that weights of order 1 have an influence
    comparable to ``dx_pred``.

    Attributes:
        max_gap_sec: Longest gap [s] between a fragment's end and the next fragment's start that may be bridged.
        base_x_error_m: Longitudinal tolerance [m] added to the reachability envelope.
        max_accel_x: Maximum longitudinal acceleration [m/s^2] of the envelope.
        max_decel_x: Maximum longitudinal deceleration [m/s^2] of the envelope (positive).
        base_y_error_m: Lateral tolerance [m].
        max_vy_m_per_s: Maximum lateral speed [m/s] over the gap.
        absolute_max_lateral_m: Hard limit of the lateral offset [m] between the two fragments.
        max_len_error_m: Maximum difference in vehicle length [m].
        y_weight: Weight of the lateral prediction error in the cost [-].
        max_lateral_ratio: Maximum lateral offset per metre of longitudinal distance [-].
        len_weight: Weight of the normalised length difference in the cost [-].
        speed_weight: Weight of the normalised speed difference in the cost [-] (the difference is first divided by
            ``dv_norm_m_per_s`` and expressed in units of ``base_x_error_m``).
        dv_norm_m_per_s: Speed difference [m/s] that counts as one unit in the speed term.
        max_search_distance_m: Maximum longitudinal distance [m] between the two fragments (default: unlimited). The
            accel/decel envelope grows quadratically with the gap and can span hundreds of metres for fast vehicles
            with a long ``max_gap_sec``, where it no longer discriminates between candidates in dense traffic.
        state_window_sec: Length [s] of the end/start window from which the fragment velocity is estimated
            (least-squares slope of ``pos_lon``/``pos_lat`` over time). None keeps the original estimate from the
            last/first 5 samples, which is noisy at fragment ends (p90 error 2.9 m/s against the provider speed on
            drone data at 10 Hz).
        max_dv_m_per_s: Hard gate on the speed difference [m/s] between the tail's and the head's velocity, plus
            ``max_dv_growth_m_per_s2`` per second of gap. Without it a stage with a short ``max_gap_sec`` accepts a
            wrong neighbour when the true continuation lies beyond its gap window (greedy cascade). Default:
            unlimited.
        max_dv_growth_m_per_s2: Growth of the speed gate per second of gap [m/s^2].
        exit_zones: Dicts with ``x_min``/``x_max``/``y_min``/``y_max`` [m] (missing keys unbounded); fragments
            ending there are not continued. None for none.
        entry_zones: Same for fragments starting there, which are not treated as continuations.
        max_overlap_sec: Also link heads that start up to this long [s] *before* the tail ends (time overlap, e.g.
            two cameras seeing the vehicle at the same time at a camera seam; I-24 MOTION merges). For such
            pairs the prediction residuals are the medians of the longitudinal and lateral differences at the
            tail's time stamps inside the overlap (head interpolated, at least 3 samples) instead of the
            constant-velocity prediction; gates ``overlap_max_dx_m`` / ``overlap_max_dy_m`` replace the envelope and
            lateral gates. A head that ends before the tail or starts before the tail starts is a duplicate, not a
            continuation. 0 keeps the original behaviour (only 0 < dt).
        overlap_max_dx_m: Longitudinal gate [m] on the median difference inside an overlap.
        overlap_max_dy_m: Lateral gate [m] on the median difference inside an overlap.
        overlap_offsets: Systematic camera disagreement at seams: dicts with ``x_min``, ``x_max`` [m] (``pos_lon``
            of the head start) and ``dx``, ``dy`` [m] (head minus tail); inside a zone the offset is subtracted from
            the overlap residuals before gating and costing. Estimated per site from unambiguous overlap pairs. A
            zone may also give ``tau`` [s]: a camera time offset, subtracted as ``tau * v_tail`` from dx (the I-24
            seam offsets grow with speed). None for no correction.
        overlap_sigma_x: ``(a, b)``: speed-dependent spread of the longitudinal overlap residual,
            ``sigma_x = a + b * |v|`` [m] (v = tail speed [m/s]). If set, the overlap pairs are gated at
            ``overlap_gate_sigma_x`` sigma_x and ``overlap_gate_sigma_y`` sigma_y and costed in sigma units,
            ``base_x_error_m * sqrt((dx/sigma_x)^2 + (dy/sigma_y)^2 + (dv/sigma_v)^2)``; the fixed overlap gates
            are then ignored. At I-24 seams sigma_x grows from about 1 m at 8 m/s to about 3.5 m at 30 m/s (camera
            time offsets). None: fixed gates, metre costs.
        overlap_sigma_y: Spread of the lateral overlap residual [m] for the sigma-unit mode; None uses 0.25 m.
        overlap_sigma_v: ``(a, b)``: speed-dependent spread of the speed difference [m/s] for the sigma-unit mode;
            None uses ``(1.0, 0.0)``.
        overlap_gate_sigma_x: Longitudinal gate in sigma_x.
        overlap_gate_sigma_y: Lateral gate in sigma_y.
        tail_speed_range: ``(v_min, v_max)`` [m/s]: only tails whose end speed lies in ``[v_min, v_max)`` are
            considered in this pass (stages per traffic state). None for all tails.
        offsets_for_gaps: Also apply ``overlap_offsets`` to gap pairs whose head starts in a seam zone (the
            prediction is shifted by ``dx + tau * v_tail`` and ``dy``): a camera time offset moves short-gap
            continuations at a seam by metres (I-24: tau * v about 3-5 m), beyond the gap envelope.
        dim_sigmas: Vehicle dimension columns and the spread [m] of their difference between two fragments of one
            vehicle, e.g. ``{"length": 0.2, "width": 0.07, "height": 0.11}`` (I-24: per-fragment detector
            dimensions are nearly constant for one vehicle). Pairs with a difference above
            ``dim_gate_sigma`` sigma in any dimension are excluded; ``base_x_error_m * d / sigma`` per dimension is
            added to the cost (gap pairs and sigma-mode overlap pairs). Per-fragment medians; missing values pass.
            None: only the length gate ``max_len_error_m``.
        dim_gate_sigma: Gate of the dimension differences in sigma.
        ambiguity_margin: If set, an assigned pair is *ambiguous* when another admissible candidate of the same
            tail or head costs less than ``cost + ambiguity_margin`` (cost units: metres, see the cost formula);
            ambiguous pairs are not linked. None: no check.
    """

    max_gap_sec: float = 6.0
    base_x_error_m: float = 2.0
    max_accel_x: float = 2.0
    max_decel_x: float = 6.0
    base_y_error_m: float = 1.0
    max_vy_m_per_s: float = 1.5
    absolute_max_lateral_m: float = 5.0
    max_len_error_m: float = 2.0
    y_weight: float = 5.0
    max_lateral_ratio: float = 0.2
    len_weight: float = 0.0
    speed_weight: float = 0.0
    dv_norm_m_per_s: float = 5.0
    max_search_distance_m: float = np.inf
    state_window_sec: float | None = None
    max_dv_m_per_s: float = np.inf
    max_dv_growth_m_per_s2: float = 0.25
    exit_zones: Sequence[Mapping[str, float]] | None = None
    entry_zones: Sequence[Mapping[str, float]] | None = None
    max_overlap_sec: float = 0.0
    overlap_max_dx_m: float = 10.0
    overlap_max_dy_m: float = 1.5
    overlap_offsets: Sequence[Mapping[str, float]] | None = None
    overlap_sigma_x: tuple[float, float] | None = None
    overlap_sigma_y: float | None = None
    overlap_sigma_v: tuple[float, float] | None = None
    overlap_gate_sigma_x: float = 3.0
    overlap_gate_sigma_y: float = 4.0
    tail_speed_range: tuple[float, float] | None = None
    offsets_for_gaps: bool = False
    dim_sigmas: Mapping[str, float] | None = None
    dim_gate_sigma: float = 4.0
    ambiguity_margin: float | None = None


#: Parameters of the current ``stitch_trajectories``; a call with any other keyword (or more than two positional
#: arguments, or a non-stage second one) uses the former flat signature ``_stitch_trajectories_flat``.
_STITCH_PARAMETERS = frozenset({"df", "stage", "id_col", "links_out"})


def _accepts_flat_parameters(func: Callable[..., TrackFrame]) -> Callable[..., TrackFrame]:
    """Let ``stitch_trajectories`` also take the flat parameters of its former signature."""

    @functools.wraps(func)
    def dispatch(*args: Any, **kwargs: Any) -> TrackFrame:  # Any: the arguments of either signature
        """Call ``func``, or ``_stitch_trajectories_flat`` for a call in the former flat form."""
        flat = (
            len(args) > 2
            or (len(args) == 2 and args[1] is not None and not isinstance(args[1], StitchingStage))
            or not kwargs.keys() <= _STITCH_PARAMETERS
        )
        return _stitch_trajectories_flat(*args, **kwargs) if flat else func(*args, **kwargs)

    return dispatch


@_accepts_flat_parameters
def stitch_trajectories(
    df: TrackFrame,
    stage: StitchingStage | None = None,
    *,
    id_col: str = C.ID,
    links_out: list[dict[str, Any]] | None = None,  # Any: IDs, floats and flags of a link record
) -> TrackFrame:
    """Stitch fragments by kinematic forward projection and one-to-one matching.

    Inspired by the fragment-association idea in Wang, Y., Gloudemans, D.,
    Ji, J., Teoh, Z. N., Liu, L., Zachár, G., Barbour, W., & Work, D. (2023).
    Automatic vehicle trajectory data reconstruction at scale
    (arXiv:2212.07907), https://doi.org/10.48550/arXiv.2212.07907;
    implemented as one-to-one bipartite matching with constant-velocity
    prediction.

    The pass runs four stages: the end state of every fragment (tail) and the start state of every fragment (head)
    outside the exit / entry zones; the gates and costs of every tail-head pair (constant-velocity prediction over
    a gap, median residuals over a time overlap); the one-to-one assignment with the ambiguity check; and the join of
    the linked fragments. Linked fragments form connected groups; each group gets the smallest of its IDs (compared
    as strings). The former flat keyword form (``stitch_trajectories(df, max_gap_sec=2.0, ...)``) is still accepted.

    Args:
        df: Trajectory points with ``id_col``, ``datum``, ``pos_lon`` and ``pos_lat`` [m] (``pos_lon`` increasing
            with travel), optionally ``speed`` [km/h], ``length`` [m] and ``class``. Not modified.
        stage: Gates and cost weights of the pass. None uses ``StitchingStage()``.
        id_col: Column of the vehicle ID.
        links_out: If a list is passed, one dict per assigned pair is appended: ``tail``, ``head``, ``dt`` [s]
            (negative = overlap), ``dx``, ``dy`` [m] (residuals), ``dv`` [m/s], ``cost``, ``n_alternatives``,
            ``confidence`` (``exp(-cost^2 / 2)`` normalised over the admissible alternatives of tail and head, cost
            in units of ``base_x_error_m``), ``ambiguous``, ``linked``.

    Returns:
        A copy of ``df`` sorted by ``[id_col, datum]`` in which the IDs of stitched fragments are replaced by one
        common ID per vehicle. The number of rows is unchanged.

    Raises:
        RuntimeError: If the number of rows changed (an internal error; checked also under ``python -O``). Raised
            by the helper ``_check_no_data_loss`` that this function calls at the end.
    """  # noqa: DOC502
    stage = stage if stage is not None else StitchingStage()
    logger.info("Starting kinematic trajectory stitching...")
    original_len = len(df)
    df = df.sort_values([id_col, C.TIME]).copy()
    df["t_sec"] = (df[C.TIME] - df[C.TIME].min()).dt.total_seconds()

    ends = _fragment_ends(df, id_col, stage)
    if ends is None:  # no tail or no head left
        return df.drop(columns=["t_sec"]).sort_values([id_col, C.TIME])
    keep_gap_residuals = links_out is not None or stage.ambiguity_margin is not None
    cost_matrix, resid = _pair_costs(ends, stage, keep_gap_residuals)
    edges = _assign_pairs(cost_matrix, resid, ends, stage, links_out)
    _join_fragments(df, id_col, edges)

    _check_no_data_loss(original_len, len(df))
    return df.drop(columns=["t_sec"]).sort_values([id_col, C.TIME])


def _stitch_trajectories_flat(
    df: TrackFrame,
    id_col: str = C.ID,
    max_gap_sec: float = 6.0,
    base_x_error_m: float = 2.0,
    max_accel_x: float = 2.0,
    max_decel_x: float = 6.0,
    base_y_error_m: float = 1.0,
    max_vy_m_per_s: float = 1.5,
    absolute_max_lateral_m: float = 5.0,
    max_len_error_m: float = 2.0,
    y_weight: float = 5.0,
    max_lateral_ratio: float = 0.2,
    len_weight: float = 0.0,
    speed_weight: float = 0.0,
    dv_norm_m_per_s: float = 5.0,
    max_search_distance_m: float = np.inf,
    state_window_sec: float | None = None,
    max_dv_m_per_s: float = np.inf,
    max_dv_growth_m_per_s2: float = 0.25,
    exit_zones: Sequence[Mapping[str, float]] | None = None,
    entry_zones: Sequence[Mapping[str, float]] | None = None,
    max_overlap_sec: float = 0.0,
    overlap_max_dx_m: float = 10.0,
    overlap_max_dy_m: float = 1.5,
    overlap_offsets: Sequence[Mapping[str, float]] | None = None,
    overlap_sigma_x: tuple[float, float] | None = None,
    overlap_sigma_y: float | None = None,
    overlap_sigma_v: tuple[float, float] | None = None,
    overlap_gate_sigma_x: float = 3.0,
    overlap_gate_sigma_y: float = 4.0,
    tail_speed_range: tuple[float, float] | None = None,
    offsets_for_gaps: bool = False,
    dim_sigmas: Mapping[str, float] | None = None,
    dim_gate_sigma: float = 4.0,
    ambiguity_margin: float | None = None,
    links_out: list[dict[str, Any]] | None = None,  # Any: IDs, floats and flags of a link record
) -> TrackFrame:
    """Former flat signature of ``stitch_trajectories`` (all stage parameters as arguments), for older code."""
    stage = StitchingStage(
        max_gap_sec=max_gap_sec,
        base_x_error_m=base_x_error_m,
        max_accel_x=max_accel_x,
        max_decel_x=max_decel_x,
        base_y_error_m=base_y_error_m,
        max_vy_m_per_s=max_vy_m_per_s,
        absolute_max_lateral_m=absolute_max_lateral_m,
        max_len_error_m=max_len_error_m,
        y_weight=y_weight,
        max_lateral_ratio=max_lateral_ratio,
        len_weight=len_weight,
        speed_weight=speed_weight,
        dv_norm_m_per_s=dv_norm_m_per_s,
        max_search_distance_m=max_search_distance_m,
        state_window_sec=state_window_sec,
        max_dv_m_per_s=max_dv_m_per_s,
        max_dv_growth_m_per_s2=max_dv_growth_m_per_s2,
        exit_zones=exit_zones,
        entry_zones=entry_zones,
        max_overlap_sec=max_overlap_sec,
        overlap_max_dx_m=overlap_max_dx_m,
        overlap_max_dy_m=overlap_max_dy_m,
        overlap_offsets=overlap_offsets,
        overlap_sigma_x=overlap_sigma_x,
        overlap_sigma_y=overlap_sigma_y,
        overlap_sigma_v=overlap_sigma_v,
        overlap_gate_sigma_x=overlap_gate_sigma_x,
        overlap_gate_sigma_y=overlap_gate_sigma_y,
        tail_speed_range=tail_speed_range,
        offsets_for_gaps=offsets_for_gaps,
        dim_sigmas=dim_sigmas,
        dim_gate_sigma=dim_gate_sigma,
        ambiguity_margin=ambiguity_margin,
    )
    return stitch_trajectories(df, stage, id_col=id_col, links_out=links_out)


# --- stage 1: candidate tails and heads -------------------------------------------------------------------------


@dataclass
class _FragmentEnds:
    """End states of the candidate tails and start states of the candidate heads, one array entry per fragment.

    Attributes:
        tail_ids: Fragment IDs of the tails.
        t_out: Time [s] of the last sample of each tail.
        x_out: ``pos_lon`` [m] of the last sample of each tail.
        y_out: ``pos_lat`` [m] of the last sample of each tail.
        vx_out: Longitudinal end velocity [m/s] of each tail.
        vy_out: Lateral end velocity [m/s] of each tail.
        l_out: Median length [m] of the end window of each tail.
        c_out: Vehicle class of each tail.
        t_first_out: Time [s] of the first sample of each tail fragment.
        head_ids: Fragment IDs of the heads.
        t_in: Time [s] of the first sample of each head.
        x_in: ``pos_lon`` [m] of the first sample of each head.
        y_in: ``pos_lat`` [m] of the first sample of each head.
        vx_in: Longitudinal start velocity [m/s] of each head.
        l_in: Median length [m] of the start window of each head.
        c_in: Vehicle class of each head.
        t_last_in: Time [s] of the last sample of each head fragment.
        samples: ``(t [s], pos_lon [m], pos_lat [m])`` per fragment ID (only with ``max_overlap_sec > 0``).
        d_out: Median dimensions [m] of the tail fragments (columns of ``dim_sigmas``); None without them.
        d_in: Median dimensions [m] of the head fragments; None without ``dim_sigmas`` columns.
        d_sig: Spreads [m] of the dimension differences; None without ``dim_sigmas`` columns.
    """

    tail_ids: Any  # Any: ID array of the tails (int or str IDs)
    t_out: FloatArray
    x_out: FloatArray
    y_out: FloatArray
    vx_out: FloatArray
    vy_out: FloatArray
    l_out: FloatArray
    c_out: Any  # Any: class array of the tails
    t_first_out: FloatArray
    head_ids: Any  # Any: ID array of the heads
    t_in: FloatArray
    x_in: FloatArray
    y_in: FloatArray
    vx_in: FloatArray
    l_in: FloatArray
    c_in: Any  # Any: class array of the heads
    t_last_in: FloatArray
    samples: dict[Any, tuple[FloatArray, FloatArray, FloatArray]]  # Any: fragment ID
    d_out: FloatArray | None
    d_in: FloatArray | None
    d_sig: FloatArray | None

    def dim_z(self, i: int, js: Any) -> FloatArray:  # Any: index array of the heads
        """Return the dimension differences between one tail and several heads in units of their spread.

        Args:
            i: Row of the tail in the tail table.
            js: Rows of the candidate heads in the head table (index array).

        Returns:
            ``|dimension difference| / sigma`` [-], shape (n heads, k dimensions); NaN (missing dimension) -> 0.
        """
        z = np.abs(self.d_in[js] - self.d_out[i]) / self.d_sig  # type: ignore[index]  # set with dim_cols
        return np.nan_to_num(z, nan=0.0)


def _fragment_ends(df: TrackFrame, id_col: str, stage: StitchingStage) -> _FragmentEnds | None:
    """Return the tails (fragment ends) and heads (fragment starts) outside the exit / entry zones; None if none."""
    df_tails, df_heads = _end_states(df, id_col, stage.state_window_sec)
    samples = _fragment_samples(df, id_col) if stage.max_overlap_sec > 0 else {}
    df_tails = _outside_zones(df_tails, stage.exit_zones)
    df_heads = _outside_zones(df_heads, stage.entry_zones)
    if df_tails.empty or df_heads.empty:
        return None

    t_out, x_out, y_out, vx_out, vy_out, l_out = df_tails[["t", "x", "y", "vx", "vy", C.LENGTH]].values.T
    dim_cols = [c for c in (stage.dim_sigmas or {}) if c in df.columns]
    d_out: FloatArray | None
    d_in: FloatArray | None
    d_sig: FloatArray | None
    d_out = d_in = d_sig = None
    if dim_cols:
        dim_med = df.groupby(id_col)[dim_cols].median()
        d_out = dim_med.reindex(df_tails[id_col]).to_numpy(dtype=float)
        d_in = dim_med.reindex(df_heads[id_col]).to_numpy(dtype=float)
        d_sig = np.array([stage.dim_sigmas[c] for c in dim_cols], dtype=float)  # type: ignore[index, arg-type]  # dim_cols is empty without dim_sigmas; numpy-stubs reject dtype=float
    t_in, x_in, y_in, vx_in, l_in = df_heads[["t", "x", "y", "vx", C.LENGTH]].values.T
    return _FragmentEnds(
        tail_ids=df_tails[id_col].values,
        t_out=t_out,
        x_out=x_out,
        y_out=y_out,
        vx_out=vx_out,
        vy_out=vy_out,
        l_out=l_out,
        c_out=df_tails["v_class"].values,
        t_first_out=df_tails["t_first"].values,  # type: ignore[arg-type]  # pandas-stubs: .values may be an ExtensionArray
        head_ids=df_heads[id_col].values,
        t_in=t_in,
        x_in=x_in,
        y_in=y_in,
        vx_in=vx_in,
        l_in=l_in,
        c_in=df_heads["v_class"].values,
        t_last_in=df_heads["t_last"].values,  # type: ignore[arg-type]  # pandas-stubs: .values may be an ExtensionArray
        samples=samples,
        d_out=d_out,
        d_in=d_in,
        d_sig=d_sig,
    )


def _end_states(df: TrackFrame, id_col: str, state_window_sec: float | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the end state of every fragment (with ``t_first``) and its start state (with ``t_last``) [s]."""
    if state_window_sec is None:
        tails = df.groupby(id_col).tail(_END_SAMPLES)
        heads = df.groupby(id_col).head(_END_SAMPLES)
    else:
        t_by_id = df.groupby(id_col)["t_sec"]
        tails = df[df["t_sec"] >= t_by_id.transform("max") - state_window_sec]
        heads = df[df["t_sec"] <= t_by_id.transform("min") + state_window_sec]

    df_tails = _window_states(tails, id_col, True, state_window_sec)
    df_heads = _window_states(heads, id_col, False, state_window_sec)
    t_range = df.groupby(id_col)["t_sec"].agg(["min", "max"])
    df_tails["t_first"] = df_tails[id_col].map(t_range["min"]).to_numpy()
    df_heads["t_last"] = df_heads[id_col].map(t_range["max"]).to_numpy()
    return df_tails, df_heads


def _fragment_samples(df: TrackFrame, id_col: str) -> dict[Any, tuple[FloatArray, FloatArray, FloatArray]]:
    """Return ``(t, x, y)`` per fragment as numpy arrays (``df`` sorted by ID): the overlap pairs read them."""
    by_id = {}
    ids_arr = df[id_col].to_numpy()
    cut = np.flatnonzero(np.r_[True, ids_arr[1:] != ids_arr[:-1], True])
    t_all, x_all, y_all = (df[c].to_numpy(dtype=float) for c in ("t_sec", C.POS_LON, C.POS_LAT))
    for a_, b_ in zip(cut[:-1], cut[1:]):
        by_id[ids_arr[a_]] = (t_all[a_:b_], x_all[a_:b_], y_all[a_:b_])
    return by_id


def _outside_zones(states: pd.DataFrame, zones: Sequence[Mapping[str, float]] | None) -> pd.DataFrame:
    """Return the fragment states whose position ``x``, ``y`` [m] lies in none of the zones."""
    for zone in zones or ():
        in_zone = (
            (states["x"] >= zone.get("x_min", -np.inf))
            & (states["x"] <= zone.get("x_max", np.inf))
            & (states["y"] >= zone.get("y_min", -np.inf))
            & (states["y"] <= zone.get("y_max", np.inf))
        )
        states = states[~in_zone]
    return states


# --- stage 2: gates and costs of the tail-head pairs ------------------------------------------------------------


def _pair_costs(
    ends: _FragmentEnds, stage: StitchingStage, keep_gap_residuals: bool
) -> tuple[FloatArray, dict[tuple[int, int], tuple[float, float, float, float]]]:
    """Return the cost matrix (tails x heads, ``_NO_LINK_COST`` where inadmissible) and the pair residuals.

    The residuals ``(dt, dx, dy, dv)`` are kept for every admissible overlap pair and, with
    ``keep_gap_residuals``, for every admissible gap pair (link records, ambiguity check).
    """
    cost_matrix = np.full((len(ends.t_out), len(ends.t_in)), _NO_LINK_COST)
    resid: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    speed_range = stage.tail_speed_range
    for i in range(len(ends.t_out)):
        dt_array = ends.t_in - ends.t_out[i]
        if speed_range is not None and not (speed_range[0] <= ends.vx_out[i] < speed_range[1]):
            continue
        if stage.max_overlap_sec > 0:
            _overlap_costs(i, dt_array, ends, stage, cost_matrix, resid)
        _gap_costs(i, dt_array, ends, stage, cost_matrix, resid, keep_gap_residuals)
    return cost_matrix, resid


def _overlap_costs(
    i: int,
    dt_array: FloatArray,
    ends: _FragmentEnds,
    stage: StitchingStage,
    cost_matrix: FloatArray,
    resid: dict[tuple[int, int], tuple[float, float, float, float]],
) -> None:
    """Enter the costs and residuals of tail ``i`` and the heads that start inside its last ``max_overlap_sec``."""
    for j in cast("Sequence[int]", np.flatnonzero((dt_array <= 0) & (dt_array > -stage.max_overlap_sec))):
        if ends.t_last_in[j] <= ends.t_out[i] or ends.t_in[j] <= ends.t_first_out[i]:
            continue  # head contained in the tail or starting before it: duplicate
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
        cost_matrix[i, j] = cost
        resid[(i, j)] = (float(dt_array[j]), dx_o, dy_o, float(ends.vx_in[j] - ends.vx_out[i]))


def _overlap_residuals(i: int, j: int, ends: _FragmentEnds, stage: StitchingStage) -> tuple[float, float] | None:
    """Return the median head-minus-tail differences ``(dx, dy)`` [m] at the tail's times inside the overlap.

    The seam offset of the zone containing the head start is subtracted; None for fewer than 3 common samples.
    """
    tt, tx, ty = ends.samples[ends.tail_ids[i]]
    th, hx, hy = ends.samples[ends.head_ids[j]]
    m = tt >= ends.t_in[j]
    if m.sum() < 3:
        return None
    dx_o = float(np.median(np.interp(tt[m], th, hx) - tx[m]))
    dy_o = float(np.median(np.interp(tt[m], th, hy) - ty[m]))
    for z in stage.overlap_offsets or ():
        if z["x_min"] <= ends.x_in[j] <= z["x_max"]:
            dx_o -= z.get("dx", 0.0) + z.get("tau", 0.0) * ends.vx_out[i]
            dy_o -= z.get("dy", 0.0)
            break
    return dx_o, dy_o


def _overlap_cost_sigma(
    i: int, j: int, dx_o: float, dy_o: float, ends: _FragmentEnds, stage: StitchingStage
) -> float | None:
    """Return the cost of an overlap pair in sigma units (``overlap_sigma_x`` set); None if a gate rejects it."""
    dv_o = abs(ends.vx_out[i] - ends.vx_in[j])
    dl_o = abs(ends.l_out[i] - ends.l_in[j])
    v_abs = abs(ends.vx_out[i])
    sx = stage.overlap_sigma_x[0] + stage.overlap_sigma_x[1] * v_abs  # type: ignore[index]  # set in this mode
    sy = stage.overlap_sigma_y if stage.overlap_sigma_y is not None else 0.25
    sv_ab = stage.overlap_sigma_v if stage.overlap_sigma_v is not None else (1.0, 0.0)
    sv = sv_ab[0] + sv_ab[1] * v_abs
    if (
        abs(dx_o) > stage.overlap_gate_sigma_x * sx
        or abs(dy_o) > stage.overlap_gate_sigma_y * sy
        or dl_o >= stage.max_len_error_m
        or dv_o > stage.max_dv_m_per_s
        or not _classes_match(ends.c_out[i], ends.c_in[j])
    ):
        return None
    zd2 = 0.0
    if ends.d_sig is not None:
        zd = ends.dim_z(i, np.array([j]))[0]
        if (zd > stage.dim_gate_sigma).any():
            return None
        zd2 = float((zd**2).sum())
    return stage.base_x_error_m * np.sqrt((dx_o / sx) ** 2 + (dy_o / sy) ** 2 + (dv_o / sv) ** 2 + zd2)


def _overlap_cost_metre(
    i: int, j: int, dx_o: float, dy_o: float, ends: _FragmentEnds, stage: StitchingStage
) -> float | None:
    """Return the cost [m] of an overlap pair under the fixed overlap gates; None if a gate rejects it."""
    dv_o = abs(ends.vx_out[i] - ends.vx_in[j])
    dl_o = abs(ends.l_out[i] - ends.l_in[j])
    if (
        abs(dx_o) > stage.overlap_max_dx_m
        or abs(dy_o) > stage.overlap_max_dy_m
        or dl_o >= stage.max_len_error_m
        or dv_o > stage.max_dv_m_per_s
        or not _classes_match(ends.c_out[i], ends.c_in[j])
    ):
        return None
    dl_n = (dl_o / stage.max_len_error_m) * stage.base_x_error_m if stage.max_len_error_m > 0 else dl_o
    dv_n = (dv_o / stage.dv_norm_m_per_s) * stage.base_x_error_m if stage.dv_norm_m_per_s > 0 else dv_o
    return np.sqrt(
        dx_o**2 + (stage.y_weight * dy_o) ** 2 + (stage.len_weight * dl_n) ** 2 + (stage.speed_weight * dv_n) ** 2
    )


def _classes_match(c_tail: Any, c_head: Any) -> bool:  # Any: vehicle class labels
    """Return whether two vehicle classes are compatible (equal, or one of them ``"unknown"``)."""
    return (c_tail == c_head) or (c_tail == "unknown") or (c_head == "unknown")


def _gap_costs(
    i: int,
    dt_array: FloatArray,
    ends: _FragmentEnds,
    stage: StitchingStage,
    cost_matrix: FloatArray,
    resid: dict[tuple[int, int], tuple[float, float, float, float]],
    keep_residuals: bool,
) -> None:
    """Enter the costs of tail ``i`` and the heads that start within ``max_gap_sec`` after its end."""
    valid_mask = (dt_array > 0) & (dt_array <= stage.max_gap_sec)
    if not np.any(valid_mask):
        return
    dt_valid = dt_array[valid_mask]
    x_pred, y_pred = _gap_prediction(i, dt_valid, ends.x_in[valid_mask], ends, stage)
    acceptable, error = _gap_gates_and_error(i, valid_mask, dt_valid, x_pred, y_pred, ends, stage)
    costs = np.full(len(error), _NO_LINK_COST)
    costs[acceptable] = error[acceptable]
    cost_matrix[i, valid_mask] = costs
    if keep_residuals:
        for j, ok, dtv, dxv, dyv, dvv in zip(
            np.flatnonzero(valid_mask),
            acceptable,
            dt_valid,
            ends.x_in[valid_mask] - x_pred,
            ends.y_in[valid_mask] - y_pred,
            ends.vx_in[valid_mask] - ends.vx_out[i],
        ):
            if ok:
                resid[(i, j)] = (float(dtv), float(dxv), float(dyv), float(dvv))


def _gap_prediction(
    i: int, dt_valid: FloatArray, x_h: FloatArray, ends: _FragmentEnds, stage: StitchingStage
) -> tuple[FloatArray, FloatArray]:
    """Return the constant-velocity prediction ``(x, y)`` [m] of tail ``i`` at the head starts (seam offsets added)."""
    x_pred = ends.x_out[i] + ends.vx_out[i] * dt_valid
    y_pred = ends.y_out[i] + ends.vy_out[i] * dt_valid
    if stage.offsets_for_gaps and stage.overlap_offsets:
        for z in stage.overlap_offsets:
            m_z = (x_h >= z["x_min"]) & (x_h <= z["x_max"])
            x_pred = np.where(m_z, x_pred + z.get("dx", 0.0) + z.get("tau", 0.0) * ends.vx_out[i], x_pred)
            y_pred = np.where(m_z, y_pred + z.get("dy", 0.0), y_pred)
    return x_pred, y_pred


def _gap_gates_and_error(
    i: int,
    valid_mask: Any,  # Any: boolean mask of the heads in the gap window
    dt_valid: FloatArray,
    x_pred: FloatArray,
    y_pred: FloatArray,
    ends: _FragmentEnds,
    stage: StitchingStage,
) -> tuple[Any, FloatArray]:  # Any: boolean mask
    """Return which heads of the gap window pass all gates of tail ``i``, and the cost [m] of every head."""
    x_h, y_h = ends.x_in[valid_mask], ends.y_in[valid_mask]
    dx_pred = np.abs(x_pred - x_h)
    dy_pred = np.abs(y_pred - y_h)

    dx_signed = x_h - ends.x_out[i]
    dx_actual = np.abs(dx_signed)
    dy_actual = np.abs(y_h - ends.y_out[i])
    dl = np.abs(ends.l_out[i] - ends.l_in[valid_mask])
    dv = np.abs(ends.vx_out[i] - ends.vx_in[valid_mask])

    x_min_possible = x_pred - 0.5 * stage.max_decel_x * (dt_valid**2) - stage.base_x_error_m
    x_max_possible = x_pred + 0.5 * stage.max_accel_x * (dt_valid**2) + stage.base_x_error_m
    valid_x_bounds = (x_h >= x_min_possible) & (x_h <= x_max_possible)
    dynamic_max_y = stage.base_y_error_m + stage.max_vy_m_per_s * dt_valid
    dynamic_max_dy_from_dx = stage.base_y_error_m + stage.max_lateral_ratio * dx_actual
    forward_motion = dx_signed >= -stage.base_x_error_m
    c_out, c_h = ends.c_out[i], ends.c_in[valid_mask]
    class_match = (c_out == c_h) | (c_out == "unknown") | (c_h == "unknown")

    acceptable = (
        forward_motion
        & valid_x_bounds
        & (dx_actual <= stage.max_search_distance_m)
        & (dy_pred < dynamic_max_y)
        & (dy_actual < dynamic_max_dy_from_dx)
        & (dy_actual < stage.absolute_max_lateral_m)
        & (dl < stage.max_len_error_m)
        & (dv <= stage.max_dv_m_per_s + stage.max_dv_growth_m_per_s2 * dt_valid)
        & class_match
    )
    dim_cost2: float | FloatArray = 0.0
    if ends.d_sig is not None:
        zd = ends.dim_z(i, np.flatnonzero(valid_mask))
        acceptable &= ~(zd > stage.dim_gate_sigma).any(axis=1)
        dim_cost2 = (stage.base_x_error_m**2) * (zd**2).sum(axis=1)

    # dl/dv as a fraction of their own gate/reference scale, rescaled into base_x_error_m units so that they are
    # commensurate with dx_pred (raw metres) instead of numerically negligible
    dl_norm = (dl / stage.max_len_error_m) * stage.base_x_error_m if stage.max_len_error_m > 0 else dl
    dv_norm = (dv / stage.dv_norm_m_per_s) * stage.base_x_error_m if stage.dv_norm_m_per_s > 0 else dv
    error = np.sqrt(
        dx_pred**2
        + (stage.y_weight * dy_pred) ** 2
        + (stage.len_weight * dl_norm) ** 2
        + (stage.speed_weight * dv_norm) ** 2
        + dim_cost2
    )
    return acceptable, error


# --- stage 3: one-to-one assignment -------------------------------------------------------------------------------


def _assign_pairs(
    cost_matrix: FloatArray,
    resid: dict[tuple[int, int], tuple[float, float, float, float]],
    ends: _FragmentEnds,
    stage: StitchingStage,
    links_out: list[dict[str, Any]] | None,  # Any: link record values
) -> list[tuple[Any, Any]]:  # Any: fragment IDs
    """Return the linked ``(tail ID, head ID)`` pairs of the minimum-cost one-to-one assignment.

    Admissible assigned pairs are linked unless ambiguous (``ambiguity_margin``); with ``links_out`` one record per
    admissible assigned pair is appended.
    """
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    edges = []
    admissible = cost_matrix < _ADMISSIBLE_BELOW
    for r, c in zip(row_ind, col_ind):
        if not admissible[r, c]:
            continue
        cost = cost_matrix[r, c]
        row_ok, col_ok = admissible[r].copy(), admissible[:, c].copy()
        row_ok[c] = col_ok[r] = False  # the pair itself is not an alternative
        alt = np.r_[cost_matrix[r, row_ok], cost_matrix[col_ok, c]]
        margin = stage.ambiguity_margin
        ambiguous = bool(margin is not None and alt.size and (alt < cost + margin).any())
        if not ambiguous:
            edges.append((ends.tail_ids[r], ends.head_ids[c]))
        if links_out is not None:
            links_out.append(_link_record(r, c, cost, alt, ambiguous, resid, ends, stage.base_x_error_m))
    return edges


def _link_record(
    r: int,
    c: int,
    cost: float,
    alt: FloatArray,
    ambiguous: bool,
    resid: dict[tuple[int, int], tuple[float, float, float, float]],
    ends: _FragmentEnds,
    base_x_error_m: float,
) -> dict[str, Any]:  # Any: link record values
    """Return the link record of the assigned pair (tail row ``r``, head column ``c``), see ``links_out``."""
    scale = base_x_error_m if base_x_error_m > 0 else 1.0
    w = np.exp(-0.5 * (np.r_[cost, alt] / scale) ** 2)
    dt_, dx_, dy_, dv_ = resid.get((r, c), (np.nan,) * 4)
    return {
        "tail": ends.tail_ids[r],
        "head": ends.head_ids[c],
        "dt": dt_,
        "dx": dx_,
        "dy": dy_,
        "dv": dv_,
        "cost": float(cost),
        "n_alternatives": int(alt.size),
        "confidence": float(w[0] / w.sum()) if w.sum() > 0 else 0.0,
        "ambiguous": ambiguous,
        "linked": not ambiguous,
    }


# --- stage 4: join the linked fragments ---------------------------------------------------------------------------


def _join_fragments(df: TrackFrame, id_col: str, edges: list[tuple[Any, Any]]) -> None:  # Any: fragment IDs
    """Give every connected group of linked fragments its smallest ID (as a string) in ``df`` (in place)."""
    G = nx.Graph()
    G.add_edges_from(edges)
    mapping = {}
    for component in nx.connected_components(G):
        ids = list(component)
        # min() over mixed id types (e.g. int ids alongside str-suffixed
        # fragment ids from synthetic testing) raises TypeError; sort by
        # string representation instead, which is still a stable,
        # deterministic choice of "canonical" id for the merged group.
        global_id = min(ids, key=str)
        for old_id in ids:
            mapping[old_id] = global_id

    if mapping:
        mask = df[id_col].isin(mapping.keys())
        df.loc[mask, id_col] = df.loc[mask, id_col].map(mapping)
        n_fragments = len(mapping) - nx.number_connected_components(G)
        logger.info(f"Successfully stitched {n_fragments} fragments.")
    else:
        logger.info("No valid gaps found to stitch.")


def _check_no_data_loss(before: int, after: int) -> None:
    """Raise if stitching changed the number of rows (explicit check, not skipped under ``python -O``).

    Args:
        before: Number of rows before stitching.
        after: Number of rows after stitching.

    Raises:
        RuntimeError: If ``after != before``.
    """
    if after != before:
        raise RuntimeError(f"Data loss! Before: {before}, After: {after}")


def _window_states(win: TrackFrame, id_col: str, is_tail: bool, state_window_sec: float | None) -> pd.DataFrame:
    """Return the end (tail) or start (head) state of every fragment from its end / start window, vectorised.

    Same definitions as the former per-group ``extract_state`` (``groupby.apply``, 127 of 246 s of a 3 200-fragment
    I-24 chunk): position and time of the last (tail) or first (head) sample; velocity = least-squares slope over the
    window (``state_window_sec`` set, >= 3 samples), else the end-to-end difference, else the speed column / 3.6
    (one sample or no time span); median length of the window; class of the last / first sample. ``win`` must be
    sorted by ``[id_col, datum]`` and carry ``t_sec``.

    Args:
        win: Samples of the end (tail) or start (head) window of every fragment, with ``t_sec`` [s].
        id_col: Column of the vehicle ID.
        is_tail: True for the end state (last sample), False for the start state (first sample).
        state_window_sec: Length of the window [s] for the slope fit; None uses the end-to-end difference.

    Returns:
        One row per fragment with ``id_col``, ``t`` [s], ``x``, ``y`` [m], ``vx``, ``vy`` [m/s], ``length`` [m] and
        ``v_class``.
    """
    ids = win[id_col].to_numpy()
    t = win["t_sec"].to_numpy(dtype=float)
    x = win[C.POS_LON].to_numpy(dtype=float)
    y = win[C.POS_LAT].to_numpy(dtype=float)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)] - 1
    n = (ends - starts + 1).astype(float)
    pick = ends if is_tail else starts
    t0 = np.repeat(t[starts], ends - starts + 1)
    tc = t - t0  # centred per group for a well-conditioned slope
    s_t = np.add.reduceat(tc, starts)
    s_tt = np.add.reduceat(tc * tc, starts)
    den = n * s_tt - s_t**2
    span = t[ends] - t[starts]
    speed = (
        (win[C.SPEED].to_numpy(dtype=float)[pick] / C.KMH_PER_MPS) if C.SPEED in win.columns else np.zeros(len(starts))
    )
    use_fit = (span > 0) & (n >= 3) & (state_window_sec is not None) & (den > 0)
    use_diff = (span > 0) & ~use_fit
    out = {}
    for name, v in (("vx", x), ("vy", y)):
        s_v = np.add.reduceat(v, starts)
        s_tv = np.add.reduceat(tc * v, starts)
        with np.errstate(invalid="ignore", divide="ignore"):
            fit = (n * s_tv - s_t * s_v) / den
            diff = (v[ends] - v[starts]) / span
        fallback = speed if name == "vx" else np.zeros(len(starts))
        out[name] = np.where(use_fit, fit, np.where(use_diff, diff, fallback))
    single = n < 2
    out["vy"] = np.where(single, 0.0, out["vy"])
    out["vx"] = np.where(single, speed, out["vx"])
    if C.LENGTH in win.columns:
        length = win.groupby(id_col, sort=True)[C.LENGTH].median().to_numpy()
    else:
        length = np.zeros(len(starts))
    v_class = win[C.CLASS].to_numpy()[pick] if C.CLASS in win.columns else np.full(len(starts), "unknown")
    return pd.DataFrame(
        {
            id_col: ids[starts],
            "t": t[pick],
            "x": x[pick],
            "y": y[pick],
            "vx": out["vx"],
            "vy": out["vy"],
            C.LENGTH: length,
            "v_class": v_class,
        }
    )


def default_stages() -> list[dict[str, float]]:
    """Return the built-in 4-stage cascade of ``cascaded_stitching``.

    The longest bridged gap grows from stage to stage (2, 5, 8, 11 s) while the position tolerances widen, so short
    gaps are linked first under tight gates and only the remaining fragment ends reach the looser stages.

    Returns:
        Four parameter dicts (``StitchingStage`` keyword arguments; fresh copies, safe to modify).
    """
    stage_1 = {
        "max_gap_sec": 2.0,
        "base_x_error_m": 1.0,
        "max_accel_x": 2.0,
        "max_decel_x": 6.0,
        "base_y_error_m": 0.5,
        "max_vy_m_per_s": 0.2,
        "max_len_error_m": 1.0,
        "y_weight": 10.0,
        "absolute_max_lateral_m": 5.0,
    }

    stage_2 = {
        "max_gap_sec": 5.0,
        "base_x_error_m": 2.0,
        "max_accel_x": 2.0,
        "max_decel_x": 3.5,
        "base_y_error_m": 1.0,
        "max_vy_m_per_s": 0.5,
        "max_len_error_m": 2.0,
        "y_weight": 6.0,
        "absolute_max_lateral_m": 5.0,
    }

    stage_3 = {
        "max_gap_sec": 8.0,
        "base_x_error_m": 3.0,
        "max_accel_x": 2.0,
        "max_decel_x": 2.5,
        "base_y_error_m": 1.5,
        "max_vy_m_per_s": 1.2,
        "max_len_error_m": 3.0,
        "y_weight": 4.0,
        "absolute_max_lateral_m": 5.0,
    }

    stage_4 = {
        "max_gap_sec": 11.0,
        "base_x_error_m": 3.0,
        "max_accel_x": 1.0,
        "max_decel_x": 1.5,
        "base_y_error_m": 1.5,
        "max_vy_m_per_s": 1.2,
        "max_len_error_m": 3.0,
        "y_weight": 4.0,
        "absolute_max_lateral_m": 2.5,
    }

    return [stage_1, stage_2, stage_3, stage_4]


def overlap_stages(
    max_overlap_sec: float = 3.0,
    overlap_max_dx_m: float = 6.0,
    overlap_max_dy_m: float = 2.0,
    ambiguity_margin: float = 1.0,
) -> list[dict[str, float]]:
    """Return the cascade for multi-camera data with overlapping fields of view (I-24 MOTION).

    A first stage links only time-overlapping fragments (``max_overlap_sec``, residuals at common times, speed
    gate 4 m/s; its gap window is closed), then the four ``default_stages`` follow unchanged for all gaps. All
    stages report ambiguous pairs (``ambiguity_margin``, m) and do not link them. On the A39 ground truth (hardly
    any overlaps) a stage 0 that also took gaps up to 1 s with its wider gates cost precision.

    Args:
        max_overlap_sec: Longest time overlap [s] of the overlap stage.
        overlap_max_dx_m: Longitudinal gate [m] of the overlap stage.
        overlap_max_dy_m: Lateral gate [m] of the overlap stage.
        ambiguity_margin: Cost margin [m] below which an alternative makes a pair ambiguous (all stages).

    Returns:
        Five parameter dicts (``StitchingStage`` keyword arguments).
    """
    stage_0 = {
        "max_gap_sec": 1e-6,  # overlaps only; gaps are left to the default stages
        "max_overlap_sec": max_overlap_sec,
        "overlap_max_dx_m": overlap_max_dx_m,
        "overlap_max_dy_m": overlap_max_dy_m,
        "base_x_error_m": 2.0,
        "max_accel_x": 2.0,
        "max_decel_x": 6.0,
        "base_y_error_m": 1.0,
        "max_vy_m_per_s": 1.5,
        "max_len_error_m": 3.0,
        "y_weight": 4.0,
        "absolute_max_lateral_m": 5.0,
        "max_dv_m_per_s": 4.0,
        "state_window_sec": 1.0,
    }
    stages = [stage_0] + default_stages()
    for st in stages:
        st["ambiguity_margin"] = ambiguity_margin
    return stages


def cascaded_stitching(
    df: TrackFrame,
    id_col: str = C.ID,
    exit_zones: Sequence[Mapping[str, float]] | None = None,
    entry_zones: Sequence[Mapping[str, float]] | None = None,
    stages: Sequence[StitchingStage | Mapping[str, Any]] | None = None,  # Any: StitchingStage field values
    links_out: list[dict[str, Any]] | None = None,  # Any: link record values
    keep_fragment_id: bool = False,
) -> TrackFrame:
    """Run the kinematic trajectory stitching in cascaded stages.

    Args:
        df: Trajectory points to stitch, as expected by ``stitch_trajectories``.
        id_col: Column of the vehicle ID.
        exit_zones: ``StitchingStage.exit_zones`` of every stage (None keeps those of ``StitchingStage`` entries).
        entry_zones: ``StitchingStage.entry_zones`` of every stage (None keeps those of ``StitchingStage`` entries).
        stages: ``StitchingStage`` objects or their keyword dicts (without the zones), each applied as one
            ``stitch_trajectories`` pass, in order (progressively looser gates as the gap tolerance grows is the
            usual pattern, but any sequence is accepted). None uses ``default_stages()``.
        links_out: If a list is passed, the link records of all stages are appended (see ``stitch_trajectories``)
            with the stage number in ``stage``.
        keep_fragment_id: Keep the original IDs in a column ``fragment_id`` (needed by ``bridge_joints``).

    Returns:
        The stitched points (same rows, merged IDs), as returned by the last ``stitch_trajectories`` pass.
    """
    df_current = df.copy()
    if keep_fragment_id and "fragment_id" not in df_current.columns:
        df_current["fragment_id"] = df_current[id_col]
    for k, params in enumerate(stages if stages is not None else default_stages()):
        stage = _cascade_stage(params, exit_zones, entry_zones)
        stage_links: list[dict[str, Any]] | None = [] if links_out is not None else None
        df_current = stitch_trajectories(df_current, stage, id_col=id_col, links_out=stage_links)
        if links_out is not None:
            links_out.extend({**rec, "stage": k} for rec in stage_links)  # type: ignore[union-attr]  # a list when links_out is
    return df_current


def _cascade_stage(
    params: StitchingStage | Mapping[str, Any],  # Any: StitchingStage field values
    exit_zones: Sequence[Mapping[str, float]] | None,
    entry_zones: Sequence[Mapping[str, float]] | None,
) -> StitchingStage:
    """Return the stage of one cascade entry with the zones of the cascade (a dict may not set the zones itself)."""
    if isinstance(params, StitchingStage):
        return replace(
            params,
            exit_zones=exit_zones if exit_zones is not None else params.exit_zones,
            entry_zones=entry_zones if entry_zones is not None else params.entry_zones,
        )
    return StitchingStage(**params, exit_zones=exit_zones, entry_zones=entry_zones)


def _fit_state(t: FloatArray, v: FloatArray, at: float, window_s: float) -> tuple[float, float]:
    """Return value and slope at ``at`` from a linear fit over the samples within ``window_s`` [s] of ``at``.

    With fewer than 3 samples (or no time span) the value of the nearest sample and slope 0.
    """
    m = np.abs(t - at) <= window_s
    if m.sum() < 3 or np.ptp(t[m]) <= 0:
        k = int(np.argmin(np.abs(t - at)))
        return float(v[k]), 0.0
    a, b = np.polyfit(t[m] - at, v[m], 1)
    return float(b), float(a)


def _hermite(t: FloatArray, t_a: float, p_a: float, v_a: float, t_b: float, p_b: float, v_b: float) -> FloatArray:
    """Return the cubic Hermite curve through ``(t_a, p_a)``, ``(t_b, p_b)`` with slopes ``v_a``, ``v_b`` at ``t``."""
    h = t_b - t_a
    u = (t - t_a) / h
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    return h00 * p_a + h10 * h * v_a + h01 * p_b + h11 * h * v_b


#: Columns bridged (Hermite) at a joint; all other columns take the value of the nearer end.
BRIDGE_COLUMNS = (C.POS_LON, C.POS_LAT, C.UTM_X, C.UTM_Y)


def _bridge_pair(
    track: TrackFrame, head: TrackFrame, trim_sec: float, fit_sec: float, rate_hz: float, max_bridge_sec: float
) -> tuple[TrackFrame, bool]:
    """Join ``track`` and the next fragment ``head`` of the same vehicle (see ``bridge_joints``).

    Args:
        track: Samples of the vehicle so far (the earlier fragments), sorted by time.
        head: Samples of the next fragment, sorted by time.
        trim_sec: Time [s] dropped at both fragment ends of the joint.
        fit_sec: Window [s] of the end-state fits.
        rate_hz: Sampling rate of the bridge [Hz].
        max_bridge_sec: Longest gap [s] that is bridged.

    Returns:
        ``(joined, bridged)``: the joined samples and whether a bridge was filled (False for a gap longer than
        ``max_bridge_sec`` or fewer than 3 samples outside the trimmed ends; the fragments are then concatenated).
    """
    t_ref = track[C.TIME].iloc[0]
    tt = (track[C.TIME] - t_ref).dt.total_seconds().to_numpy()
    th = (head[C.TIME] - t_ref).dt.total_seconds().to_numpy()
    if th[0] - tt[-1] > max_bridge_sec:  # long gap: keep it (kinematics/imputation decide)
        return pd.concat([track, head]), False
    t_a = min(tt[-1], th[0]) - trim_sec
    t_b = max(tt[-1], th[0]) + trim_sec
    keep_t, keep_h = tt <= t_a, th >= t_b
    if keep_t.sum() < 3 or keep_h.sum() < 3:
        return pd.concat([track, head[th > tt[-1]]]), False
    t_a, t_b = tt[keep_t][-1], th[keep_h][0]
    n = max(int(round((t_b - t_a) * rate_hz)) - 1, 0)
    tb = t_a + (np.arange(1, n + 1) / (n + 1)) * (t_b - t_a)
    last = track.iloc[np.flatnonzero(keep_t)[-1]]
    first = head.iloc[np.flatnonzero(keep_h)[0]]
    near_tail = tb - t_a <= t_b - tb
    br = pd.DataFrame({c: np.where(near_tail, last[c], first[c]) for c in track.columns if c != C.TIME})
    br[C.TIME] = t_ref + pd.to_timedelta(tb, unit="s")
    for col in BRIDGE_COLUMNS:
        if col in track.columns and col in head.columns:
            pa, va = _fit_state(tt[keep_t], track[col].to_numpy(dtype=float)[keep_t], t_a, fit_sec)
            pb, vb = _fit_state(th[keep_h], head[col].to_numpy(dtype=float)[keep_h], t_b, fit_sec)
            br[col] = _hermite(tb, t_a, pa, va, t_b, pb, vb)
    br["is_bridge"] = True
    return pd.concat([track[keep_t], br[track.columns], head[keep_h]]), True


def bridge_joints(
    df: TrackFrame,
    id_col: str = C.ID,
    fragment_col: str = "fragment_id",
    trim_sec: float = 0.5,
    fit_sec: float = 0.5,
    rate_hz: float | None = None,
    max_bridge_sec: float = 4.0,
) -> TrackFrame:
    """Join the fragments of each stitched vehicle with cubic Hermite bridges.

    Stitching only relabels; time-overlapping fragments of one vehicle (camera seams) then interleave two
    cameras' samples, and plain concatenation leaves steps at every joint. Per vehicle and joint (fragments in
    order of their first sample): the last ``trim_sec`` of the earlier and the first ``trim_sec`` of the later
    fragment are dropped (spline overshoot at fragment ends), and the joint is filled at ``rate_hz`` with a cubic
    Hermite curve matching position and velocity (linear fits over ``fit_sec``) on both sides, in ``pos_lon``,
    ``pos_lat`` and, if present, ``utm_x``/``utm_y`` (C1). Gaps longer than ``max_bridge_sec`` are kept.

    Args:
        df: Stitched points with ``id_col``, ``fragment_col`` (original IDs, ``cascaded_stitching(...,
            keep_fragment_id=True)``), ``datum`` and the position columns. Not modified.
        id_col: Column of the vehicle ID.
        fragment_col: Column of the original fragment ID.
        trim_sec: Time [s] dropped at both fragment ends of a joint.
        fit_sec: Window [s] of the end-state fits.
        rate_hz: Sampling rate [Hz] of the bridge; None takes the median sampling rate of the fragments (25 Hz if
            it cannot be determined).
        max_bridge_sec: Longest gap [s] that is bridged.

    Returns:
        Points sorted by ``[id_col, datum]`` with ``is_bridge`` (True on bridge samples) and ``stitch_joint``
        (True on the first sample of each bridge). Rows change: trimmed samples are dropped, bridges added.

    Raises:
        KeyError: If ``fragment_col`` is missing.
    """
    if fragment_col not in df.columns:
        raise KeyError(f"bridge_joints needs {fragment_col!r}; run cascaded_stitching(..., keep_fragment_id=True)")
    d = df.sort_values([id_col, C.TIME]).copy()
    d["is_bridge"] = False
    if rate_hz is None:
        step = d.groupby(fragment_col)[C.TIME].diff().dt.total_seconds().median()
        rate_hz = 1.0 / step if step and step > 0 else 25.0
    out = []
    for _, veh in d.groupby(id_col, sort=False):
        frags = [g for _, g in veh.groupby(fragment_col, sort=False)]
        if len(frags) == 1:
            out.append(veh)
            continue
        frags.sort(key=lambda g: g[C.TIME].iloc[0])
        track = frags[0]
        for head in frags[1:]:
            track, bridged = _bridge_pair(track, head, trim_sec, fit_sec, rate_hz, max_bridge_sec)
        out.append(track)
    res = pd.concat(out).sort_values([id_col, C.TIME]).reset_index(drop=True)
    new_run = res["is_bridge"] & ~res.groupby(id_col)["is_bridge"].shift(fill_value=False)
    res["stitch_joint"] = new_run.astype(bool)
    return res


#: Columns interpolated in time during imputation. All other columns take the
#: value of the nearest original sample.
IMPUTE_CONTINUOUS_COLUMNS = (
    C.POS_LON,
    C.POS_LAT,
    C.UTM_X,
    C.UTM_Y,
    C.POS_LAT_RAW,
    C.Y_CORRECTION,
    C.POS_LON_REF,
)


def _impute_single_vehicle(args: tuple[TrackFrame, int, str, float]) -> TrackFrame:
    """Re-grid one vehicle's track; see ``impute_trajectories``.

    Args:
        args: ``(df_grp, step_ns, id_col, max_gap_sec)``: the vehicle's samples, the grid step [ns], the ID column
            (unused) and the longest gap [s] that is filled.

    Returns:
        The re-gridded samples with ``is_imputed`` (GeoDataFrame for GeoDataFrame input).
    """
    df_grp, step_ns, id_col, max_gap_sec = args

    df_grp = df_grp.drop(columns=[C.SPEED, C.ACCELERATION], errors="ignore")
    t_all = _to_ns(df_grp[C.TIME])
    order = np.argsort(t_all, kind="stable")
    df_grp = df_grp.iloc[order]
    t = t_all[order]
    keep = np.concatenate(([True], np.diff(t) > 0))
    df_grp, t = df_grp.iloc[keep], t[keep]

    # Grid anchored at the whole second before the first sample, built from
    # integer nanoseconds so that it does not drift.
    t0 = (t[0] // 1_000_000_000) * 1_000_000_000
    k_first = -((t0 - t[0]) // step_ns)
    k_last = (t[-1] - t0) // step_ns
    grid = t0 + np.arange(k_first, k_last + 1, dtype=np.int64) * step_ns

    # Grid points with an original sample within half a frame are observed;
    # the others are imputed, unless they fall into a gap that is too long.
    right = np.clip(np.searchsorted(t, grid, side="left"), 0, len(t) - 1)
    left = np.clip(right - 1, 0, len(t) - 1)
    dist_left = np.abs(grid - t[left])
    dist_right = np.abs(t[right] - grid)
    nearest = np.where(dist_left <= dist_right, left, right)
    is_imputed = np.minimum(dist_left, dist_right) > step_ns / 2
    gap_ns = np.where(t[right] >= grid, t[right], t[-1]) - np.where(t[left] <= grid, t[left], t[0])
    too_long = is_imputed & (gap_ns > max_gap_sec * C.NS_PER_S)
    grid, nearest, is_imputed = grid[~too_long], nearest[~too_long], is_imputed[~too_long]

    out = {}
    t_rel = (t - t[0]) / C.NS_PER_S
    grid_rel = (grid - t[0]) / C.NS_PER_S
    continuous = [
        c for c in IMPUTE_CONTINUOUS_COLUMNS if c in df_grp.columns and pd.api.types.is_numeric_dtype(df_grp[c])
    ]
    for col in continuous:
        values = df_grp[col].to_numpy(dtype=np.float64)
        valid = ~np.isnan(values)
        if valid.sum() >= 3:
            out[col] = PchipInterpolator(t_rel[valid], values[valid], extrapolate=False)(grid_rel)
        elif valid.sum() == 2:
            out[col] = np.interp(grid_rel, t_rel[valid], values[valid])
        else:
            out[col] = np.full(len(grid), values[valid][0] if valid.any() else np.nan)

    geom_col = df_grp.geometry.name if isinstance(df_grp, gpd.GeoDataFrame) else None
    for col in df_grp.columns:
        if col not in out and col != C.TIME:
            out[col] = df_grp[col].to_numpy()[nearest]
    out[C.TIME] = _from_ns(grid, df_grp[C.TIME]).to_numpy()
    out[C.IS_IMPUTED] = is_imputed

    res = pd.DataFrame(out)[[c for c in df_grp.columns] + [C.IS_IMPUTED]]
    if geom_col is not None:
        if C.UTM_X in continuous and C.UTM_Y in continuous:
            geometry = gpd.points_from_xy(res[C.UTM_X], res[C.UTM_Y])
        else:
            geometry = gpd.GeoSeries(res[geom_col]).values
        res = gpd.GeoDataFrame(res.drop(columns=[geom_col]), geometry=geometry, crs=df_grp.crs)
        res = res[[c for c in df_grp.columns] + [C.IS_IMPUTED]]
    return res


def impute_trajectories(
    df_stitched: TrackFrame,
    id_col: str = C.ID,
    fps: int = 30,
    n_cores: int | None = None,
    max_gap_sec: float = 3.0,
) -> TrackFrame:
    """Re-grid each track to a regular frame rate and fill short gaps.

    Each vehicle gets a regular grid ``t0 + k / fps`` (``t0`` = the whole
    second before its first sample), built from integer nanoseconds so that
    it does not drift. On this grid:

    * Continuous columns (``pos_lon``, ``pos_lat``, ``utm_x``, ``utm_y``,
      ``pos_lat_raw``, ``y_correction``, ``pos_lon_ref``) are interpolated
      per vehicle (PCHIP for three or more samples, else linear).
    * All other columns (``orientation``, ``class``, ``length``, ``lane``,
      ...) take the value of the nearest original sample.
    * The geometry is rebuilt per vehicle from ``utm_x``/``utm_y`` if both
      are present.
    * ``is_imputed`` is True for grid points without an original sample
      within half a frame.
    * Grid points inside a gap longer than ``max_gap_sec`` are left out, so
      the vehicle keeps a gap there.

    Imputation only interpolates positions. Any ``speed``/``acceleration``
    columns are dropped; kinematics come from Step 3 of the pipeline.

    Args:
        df_stitched: Trajectory points with ``id_col`` and ``datum``. Not modified.
        id_col: Column of the vehicle ID.
        fps: Target frame rate [Hz].
        n_cores: Number of worker processes. None or 1 runs sequentially, which is faster for typical recordings
            (see ``detect_lane_changes``). With ``n_cores > 1`` on Windows the calling script needs an
            ``if __name__ == "__main__":`` guard.
        max_gap_sec: Longest gap [s] that is filled.

    Returns:
        The re-gridded points with ``is_imputed`` (GeoDataFrame for GeoDataFrame input), sorted by
        ``[id_col, datum]``.
    """
    unique_ids = df_stitched[id_col].nunique()
    logger.info(f"Imputing {unique_ids} vehicles at {fps} FPS...")

    step_ns = int(round(C.NS_PER_S / fps))
    groups = [group for _, group in df_stitched.groupby(id_col)]
    worker_args = [(grp, step_ns, id_col, max_gap_sec) for grp in groups]

    if n_cores is None or n_cores <= 1 or len(groups) < 2:
        results = [_impute_single_vehicle(arg) for arg in worker_args]
    else:
        with ProcessPoolExecutor(max_workers=n_cores) as executor:
            results = list(executor.map(_impute_single_vehicle, worker_args))

    df_imputed = pd.concat(results, ignore_index=True)
    if isinstance(df_stitched, gpd.GeoDataFrame) and isinstance(results[0], gpd.GeoDataFrame):
        df_imputed = gpd.GeoDataFrame(df_imputed, geometry=df_stitched.geometry.name, crs=df_stitched.crs)
    df_imputed = df_imputed.sort_values([id_col, C.TIME]).reset_index(drop=True)
    return df_imputed


#: The five cascade stages of the preset ``drone_hgv_paper`` (gates and weights per stage, as in
#: ``stitch_trajectories``; ``tests/processing/stitching/test_entry.py`` checks that they equal the preset).
PAPER_STAGES: tuple[dict[str, float], ...] = (
    {
        "max_gap_sec": 2.0,
        "base_x_error_m": 1.0,
        "max_accel_x": 2.0,
        "max_decel_x": 6.0,
        "base_y_error_m": 0.5,
        "max_vy_m_per_s": 0.2,
        "max_len_error_m": 1.0,
        "y_weight": 10.0,
        "absolute_max_lateral_m": 5.0,
    },
    {
        "max_gap_sec": 5.0,
        "base_x_error_m": 2.0,
        "max_accel_x": 2.0,
        "max_decel_x": 3.5,
        "base_y_error_m": 1.0,
        "max_vy_m_per_s": 0.5,
        "max_len_error_m": 2.0,
        "y_weight": 6.0,
        "absolute_max_lateral_m": 5.0,
    },
    {
        "max_gap_sec": 8.0,
        "base_x_error_m": 3.0,
        "max_accel_x": 0.75,
        "max_decel_x": 1.0,
        "base_y_error_m": 1.5,
        "max_vy_m_per_s": 1.2,
        "max_len_error_m": 3.0,
        "y_weight": 4.0,
        "absolute_max_lateral_m": 5.0,
        "state_window_sec": 1.0,
        "max_dv_m_per_s": 3.0,
        "max_dv_growth_m_per_s2": 0.25,
    },
    {
        "max_gap_sec": 11.0,
        "base_x_error_m": 3.0,
        "max_accel_x": 0.75,
        "max_decel_x": 1.0,
        "base_y_error_m": 1.5,
        "max_vy_m_per_s": 1.2,
        "max_len_error_m": 3.0,
        "y_weight": 4.0,
        "absolute_max_lateral_m": 2.5,
        "state_window_sec": 1.0,
        "max_dv_m_per_s": 3.0,
        "max_dv_growth_m_per_s2": 0.25,
    },
    {
        "max_gap_sec": 16.0,
        "base_x_error_m": 3.0,
        "max_accel_x": 0.5,
        "max_decel_x": 1.0,
        "base_y_error_m": 0.75,
        "max_vy_m_per_s": 0.2,
        "max_len_error_m": 3.0,
        "y_weight": 4.0,
        "absolute_max_lateral_m": 1.5,
        "speed_weight": 1.0,
        "state_window_sec": 1.0,
        "max_dv_m_per_s": 3.0,
        "max_dv_growth_m_per_s2": 0.25,
    },
)


@dataclass(frozen=True, eq=False)
class StitchingResult:
    """Result of ``stitch_fragments``.

    Attributes:
        tracks: The stitched samples (merged IDs).
        links: One record per link of two fragments (``stitch_trajectories``), with the stage number in ``stage``.
    """

    tracks: TrackFrame
    links: pd.DataFrame


_bridge = bridge_joints  # the entry function below has a parameter of the same name


def stitch_fragments(
    tracks: TrackFrame,
    *,
    stages: Sequence[StitchingStage | Mapping[str, Any]] | Literal["overlap"] | None = PAPER_STAGES,
    bridge_joints: bool = False,
    bridge_trim_sec: float = 0.5,
) -> StitchingResult:
    """Link the fragments of one vehicle into one track and optionally bridge the joints.

    Entry function of page 04 of the pipeline steps 01-10 (``docs/pipeline/04_stitching_imputation.md``). Requires
    the columns ``id``, ``datum``, ``pos_lon`` and ``pos_lat`` [m] (``project_to_reference_line``); ``class``,
    ``length`` and ``speed`` are used if present. Rewrites ``id`` (one ID per stitched vehicle) and adds
    ``fragment_id`` when the joints are bridged. Method: cascaded one-to-one matching of fragment ends with a
    constant-velocity prediction (after Wang et al. 2023), joints bridged with cubic Hermite curves.

    Example:
        >>> import trajlab
        >>> from trajlab.processing.reference_line import project_to_reference_line
        >>> from trajlab.processing.stitching import stitch_fragments
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = project_to_reference_line(raw[raw["orientation"] > 0], ref_east)
        >>> result = stitch_fragments(tracks)
        >>> stitched, links = result.tracks, result.links

    Args:
        tracks: Samples of one direction of travel. Not modified.
        stages: Cascade stages (``StitchingStage`` objects or their keyword dicts), ``"overlap"`` for
            ``overlap_stages()`` (multi-camera data with overlapping views) or None for the 4 built-in stages
            (``default_stages()``). Defaults to ``PAPER_STAGES`` (preset ``drone_hgv_paper``).
        bridge_joints: Fill the joints of stitched vehicles with cubic Hermite curves (``bridge_joints``). Defaults
            to False.
        bridge_trim_sec: Time [s] trimmed at each side of a joint before it is bridged. Defaults to 0.5.

    Returns:
        The stitched samples and the link records.
    """
    require_columns(tracks, (C.ID, C.TIME, C.POS_LON, C.POS_LAT), "stitch_fragments")
    # 1. the cascade, one stitch_trajectories pass per stage
    links: list[dict[str, Any]] = []
    stage_list = overlap_stages() if stages == "overlap" else stages
    out = cascaded_stitching(tracks, id_col=C.ID, stages=stage_list, links_out=links, keep_fragment_id=bridge_joints)
    # 2. optionally bridge the joints
    if bridge_joints:
        out = _bridge(out, id_col=C.ID, trim_sec=bridge_trim_sec)
    return StitchingResult(tracks=out, links=pd.DataFrame(links))
