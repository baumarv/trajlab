# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Enforce platoon consistency in the Montanino & Punzo reconstruction (optional post-pass).

**Experimental.** Not part of the supported API: kept for reproducibility of documented
experiments; interfaces may change or be removed without notice.

Montanino & Punzo (2015, Sec. 2.3.1) reconstruct a vehicle only after its
leaders, so that the spacing to the reconstructed leader can be kept
positive ("platoon consistency", Eq. 2e and Eq. 3l). Because vehicles
change leaders over time, this needs an order of processing:

* The *leader-follower hierarchy tree* has one node per vehicle and an edge
  from every leader to every vehicle that followed it at some time
  (``id_front``). Vehicles that overtake each other lead each other at
  different times; such "circular dependencies" are the strongly connected
  groups of this directed graph and share one layer.
* Layer 1 holds the vehicles (groups) without a leader; every other group is
  placed one layer below the deepest layer among its leaders.

``platoon_consistency_post_pass`` then re-runs Step 3 of the reconstruction
(``reconstruct_constrained_windows``) with the spacing constraints, layer by
layer, on the 10 Hz output positions, iterating within circular groups until
nothing changes or ``max_platoon_iterations`` is reached.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import EPS, require_columns
from trajlab.typing import FloatArray, TrackFrame
from trajlab.reconstruction_params import MontaninoPunzoConfig
from trajlab.processing.kinematics.montanino_punzo import (
    _runs,
    mp_speed_acceleration,
    reconstruct_constrained_windows,
)

logger = logging.getLogger(__name__)


@dataclass
class LeaderFollowerTree:
    """Leader-follower hierarchy of a recording.

    Attributes:
        layers: ``layers[i]`` lists the groups of layer ``i + 1``; each group is a sorted list of vehicle IDs (more
            than one ID = circular dependency).
        vehicle_layer: Vehicle ID -> layer (1-based).
        graph: Directed graph leader -> follower.
    """

    layers: list[list[list[Any]]]  # Any: vehicle IDs (int or str)
    vehicle_layer: dict[Any, int]
    graph: nx.DiGraph = field(repr=False)

    @property
    def circular_groups(self) -> list[list[Any]]:
        """Groups with more than one vehicle."""
        return [g for layer in self.layers for g in layer if len(g) > 1]


def build_leader_follower_tree(df: TrackFrame, id_col: str = C.ID, leader_col: str = C.ID_FRONT) -> LeaderFollowerTree:
    """Build the leader-follower hierarchy tree (Montanino & Punzo 2015, Sec. 2.3.1).

    Args:
        df: Rows with a vehicle ID and the ID of its leader (NaN = none); leaders not in ``df`` are ignored.
        id_col: Column of the vehicle ID.
        leader_col: Column of the leader ID.

    Returns:
        The tree; every vehicle of ``df`` appears in exactly one group of one layer.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(df[id_col].unique())
    pairs = df[[leader_col, id_col]].dropna().drop_duplicates()
    for leader, follower in pairs.itertuples(index=False):
        leader = type(follower)(leader) if not isinstance(leader, type(follower)) else leader
        if leader != follower and leader in graph:
            graph.add_edge(leader, follower)

    condensed = nx.condensation(graph)  # one node per strongly connected group, a DAG
    layer_of: dict[Any, int] = {}  # Any: node of the condensed graph
    for node in nx.topological_sort(condensed):
        parents = list(condensed.predecessors(node))
        layer_of[node] = 1 + max((layer_of[p] for p in parents), default=0)
    n_layers = max(layer_of.values(), default=0)
    layers: list[list[list[Any]]] = [[] for _ in range(n_layers)]  # Any: vehicle IDs
    vehicle_layer = {}
    layer: Any  # Any: layer number here, list of groups below
    for node, layer in layer_of.items():
        members = sorted(condensed.nodes[node]["members"], key=str)
        layers[layer - 1].append(members)
        for vid in members:
            vehicle_layer[vid] = layer
    for layer in layers:
        layer.sort(key=lambda g: str(g[0]))
    return LeaderFollowerTree(layers=layers, vehicle_layer=vehicle_layer, graph=graph)


def _leader_arrays(
    df: TrackFrame,
    veh: TrackFrame,
    positions: Mapping[Any, pd.Series],  # Any: vehicle IDs
    length_col: str,
    default_length: float,
) -> tuple[FloatArray, FloatArray]:
    """Return the leader position [m] and ``(L_lead + L) / 2`` [m] aligned with the ``veh`` rows.

    NaN where the row has no leader or the leader has no position at that time.
    """
    leader_x = np.full(len(veh), np.nan)
    offset = np.full(len(veh), np.nan)
    lengths = df.groupby(C.ID)[length_col].first() if length_col in df.columns else None
    own_len = lengths.get(veh[C.ID].iloc[0], default_length) if lengths is not None else default_length
    for i, (t, lead) in enumerate(zip(veh[C.TIME].to_numpy(), veh[C.ID_FRONT].to_numpy())):
        if pd.isna(lead) or lead not in positions:
            continue
        lead_pos = positions[lead]
        if t in lead_pos.index:
            leader_x[i] = lead_pos.loc[t]
            lead_len = lengths.get(lead, default_length) if lengths is not None else default_length
            offset[i] = (lead_len + own_len) / 2.0
    return leader_x, offset


def platoon_consistency_post_pass(
    df: TrackFrame, mp_config: MontaninoPunzoConfig, default_length_m: float = C.DEFAULT_VEHICLE_LENGTH_M
) -> tuple[TrackFrame, dict[str, Any]]:  # Any: report values (tree, counts, dicts)
    """Re-run Step 3 of the reconstruction with the platoon constraints (Eq. 2e/3l), layer by layer.

    Works on the output grid (constant spacing ``1 / mp_config.rate_hz``,
    which must equal the output rate). Per vehicle, the leader's current
    position at each grid time comes from the vehicles already processed
    (or, inside a circular group, from the current state of the group).
    Only vehicles with a spacing below ``h_min`` to their current leader
    are processed, and of their reconstructed windows only those within
    ``window_lookahead`` samples of such a violation are kept; as in the
    paper, windows are triggered by unphysical accelerations, so a spacing
    violation without one is reported but not fixed.
    Samples changed here get new ``pos_lon``, ``speed`` and ``acceleration``
    (Eq. 1 at the reconstruction rate, mapped to the grid like in Step 3)
    and ``mp_reconstructed = True``. Speeds/accelerations elsewhere are kept.

    DEVIATIONS: the paper runs the whole reconstruction in hierarchy order;
    here only Step 3 is re-run as a post-pass, because the leaders are only
    known after Step 6. Spacing uses centre positions: ``leader_x - x -
    (L_lead + L) / 2 >= h_min``.

    Args:
        df: Pipeline output after Step 6 (``id``, ``datum``, ``pos_lon`` [m], ``speed`` [km/h], ``acceleration``
            [m/s^2], ``id_front``, optionally ``length`` [m] and ``clearance_front`` [m]) on a regular grid.
        mp_config: ``MontaninoPunzoConfig`` (reconstruction parameters, ``h_min_m``, ``rate_hz``,
            ``max_platoon_iterations``).
        default_length_m: Vehicle length [m] when ``length`` is missing.

    Returns:
        ``(df_new, report)``: the updated frame sorted by ``id`` and time (surroundings are *not* recomputed here)
        and a dict with ``tree``, ``layers``, ``circular_groups``, ``largest_circular_group``,
        ``group_iterations`` (per circular group), ``counters`` and ``rows_below_h_min_before`` (rows with
        ``clearance_front`` below ``h_min`` before the pass).
    """
    dt = 1.0 / mp_config.rate_hz
    out = df.sort_values([C.ID, C.TIME]).copy()
    tree = build_leader_follower_tree(out)
    counters = {"windows": 0, "windows_enlarged": 0, "windows_failed": 0, "vehicles_changed": 0}
    positions = {vid: g.set_index(C.TIME)[C.POS_LON] for vid, g in out.groupby(C.ID)}
    changed_rows = pd.Series(False, index=out.index)
    group_iterations = {}

    def spacing_violations(frame: TrackFrame) -> int:
        """Count the rows whose clearance to the leader is below ``h_min``.

        Args:
            frame: Samples with ``clearance_front`` [m].

        Returns:
            Number of rows with ``clearance_front`` below ``mp_config.h_min_m``; 0 without the column.
        """
        clearance = frame.get(C.CLEARANCE_FRONT)
        return int((clearance < mp_config.h_min_m).sum()) if clearance is not None else 0

    before = spacing_violations(out)

    for layer in tree.layers:
        for group in layer:
            n_iter = mp_config.max_platoon_iterations if len(group) > 1 else 1
            for iteration in range(n_iter):
                any_change = False
                for vid in group:
                    veh = out[out[C.ID] == vid]
                    if len(veh) < 6:
                        continue
                    leader_x, offset = _leader_arrays(out, veh, positions, C.LENGTH, default_length_m)
                    if np.isnan(leader_x).all():
                        continue
                    x_old = veh[C.POS_LON].to_numpy(dtype=float)
                    violation = ~np.isnan(leader_x) & (leader_x - x_old - offset < mp_config.h_min_m)
                    if not violation.any():
                        continue
                    x_rec, window_changed = reconstruct_constrained_windows(
                        x_old, mp_config, dt=dt, leader_x=leader_x, spacing_offset=offset, vehicle_id=vid,
                        counters=counters,
                    )  # fmt: skip
                    # Keep only windows near a violation; every window keeps the
                    # distance travelled (Eq. 3k), so samples outside stay as they are.
                    x_new, mask = x_old.copy(), np.zeros(len(x_old), dtype=bool)
                    reach = mp_config.window_lookahead
                    for i0, i1 in _runs(window_changed):
                        if violation[max(i0 - reach, 0) : i1 + reach + 1].any():
                            x_new[i0 : i1 + 1] = x_rec[i0 : i1 + 1]
                            mask[i0 : i1 + 1] = True
                    if not mask.any() or np.allclose(x_new, x_old, atol=1e-6):
                        continue
                    any_change = True
                    v, a = mp_speed_acceleration(x_new, dt)
                    t_rel = np.arange(len(x_new)) * dt
                    speed = np.interp(t_rel, t_rel[1:] - dt / 2, v[1:]) * C.KMH_PER_MPS
                    acc = np.interp(t_rel, t_rel[2:] - dt, a[2:])
                    idx = veh.index
                    out.loc[idx, C.POS_LON] = x_new
                    out.loc[idx[mask], C.SPEED] = np.abs(speed[mask])
                    out.loc[idx[mask], C.ACCELERATION] = acc[mask]
                    changed_rows.loc[idx[mask]] = True
                    positions[vid] = pd.Series(x_new, index=veh[C.TIME].to_numpy())
                if len(group) > 1:
                    group_iterations[tuple(group)] = iteration + 1
                if not any_change:
                    break
    if C.MP_RECONSTRUCTED in out.columns:
        out[C.MP_RECONSTRUCTED] = out[C.MP_RECONSTRUCTED].astype(bool) | changed_rows
    counters["vehicles_changed"] = int(out.loc[changed_rows, C.ID].nunique())
    report = {
        "tree": tree,
        "layers": len(tree.layers),
        "circular_groups": len(tree.circular_groups),
        "largest_circular_group": max((len(g) for g in tree.circular_groups), default=0),
        "group_iterations": group_iterations,
        "counters": counters,
        "rows_below_h_min_before": before,
    }
    logger.info(
        f"Platoon post-pass: {report['layers']} layers, {report['circular_groups']} circular groups, "
        f"{counters['windows']} windows reconstructed, {counters['vehicles_changed']} vehicles changed"
    )
    return out, report


@dataclass(frozen=True, eq=False)
class PlatoonResult:
    """Result of ``enforce_platoon_consistency``.

    Attributes:
        tracks: The samples after the post-pass and the new surroundings.
        report: The report of ``platoon_consistency_post_pass`` plus ``rows_below_h_min_after``; None if skipped.
    """

    tracks: TrackFrame
    report: dict[str, Any] | None = None  # Any: report values (tree, counts, dicts)


def enforce_platoon_consistency(
    tracks: TrackFrame,
    *,
    mp: MontaninoPunzoConfig | None = None,
    output_rate_hz: float | None = 10.0,
    default_vehicle_length_m: float = C.DEFAULT_VEHICLE_LENGTH_M,
    tie_tolerance_m: float = 0.001,
    direction_consistency_min: float = 0.9,
) -> PlatoonResult:
    """Apply the platoon consistency of Montanino & Punzo (Eq. 2e/3l), then compute the surroundings again.

    Runs after ``compute_surroundings`` of page 10 (method on page 05 of the pipeline steps 01-10,
    ``docs/pipeline/05_kinematics.md``); off in the preset ``drone_hgv_paper``. Requires the columns ``id``,
    ``datum``, ``pos_lon`` [m], ``speed`` [km/h], ``acceleration`` [m/s^2] and ``id_front`` on the output grid at
    ``mp.rate_hz``; changes ``pos_lon``, ``speed`` and ``acceleration`` of followers that come closer than
    ``mp.h_min_m`` to their leader and recomputes the surroundings columns. Skipped with a warning on another grid.

    Example:
        >>> from trajlab.processing.kinematics.platoon import enforce_platoon_consistency
        >>> result = enforce_platoon_consistency(on_grid_with_surroundings, output_rate_hz=10.0)  # doctest: +SKIP

    Args:
        tracks: Samples on the output grid with the surroundings. Not modified.
        mp: Montanino & Punzo parameters (``h_min_m``, ``rate_hz``, the reconstruction parameters); None uses
            ``MontaninoPunzoConfig()``.
        output_rate_hz: Rate [Hz] of the output grid of ``tracks``. Defaults to 10.0.
        default_vehicle_length_m: Length [m] of vehicles without a ``length``. Defaults to 4.5.
        tie_tolerance_m: Tie tolerance [m] of ``compute_surroundings``. Defaults to 0.001.
        direction_consistency_min: Minimum share (0-1) of vehicles whose ``pos_lon`` increases. Defaults to 0.9.

    Returns:
        The samples and the report.
    """
    from trajlab.analysis.interactions.surroundings import compute_surroundings
    from trajlab.processing.reference_line.projection import check_pos_lon_increasing

    mp = mp or MontaninoPunzoConfig()
    if tracks.empty:
        return PlatoonResult(tracks=tracks)
    require_columns(
        tracks, (C.ID, C.TIME, C.POS_LON, C.SPEED, C.ACCELERATION, C.ID_FRONT), "enforce_platoon_consistency"
    )
    if output_rate_hz is None or abs(output_rate_hz - mp.rate_hz) > EPS:
        logger.warning(
            f"Platoon consistency skipped: needs the output grid at mp.rate_hz = {mp.rate_hz} Hz "
            f"(resampling.rate_hz = {output_rate_hz})"
        )
        return PlatoonResult(tracks=tracks)
    # 1. the post-pass on the leader-follower tree
    out, report = platoon_consistency_post_pass(tracks, mp, default_vehicle_length_m)
    # 2. the surroundings of the changed positions
    check_pos_lon_increasing(out, "compute_surroundings", direction_consistency_min)
    out = compute_surroundings(out, default_length_m=default_vehicle_length_m, tie_tolerance_m=tie_tolerance_m)
    report["rows_below_h_min_after"] = int((out[C.CLEARANCE_FRONT] < mp.h_min_m).sum())
    return PlatoonResult(tracks=out, report=report)
