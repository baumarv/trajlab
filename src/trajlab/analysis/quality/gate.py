# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Event-level data-quality gate for gap-acceptance, lane-change and follower analyses, and the site-level rates.

Main functions: ``evaluate_gate`` (pass or fail per event and analysis, with the reason), ``track_ends`` (where the
tracks begin and end, and whether that is legitimate) and ``spawn_vanish_rates`` (track starts and ends inside the
view per vehicle-km). They take the output of the pipeline (``TrackFrame``: ``id``, ``datum``, ``pos_lon``,
``pos_lat``, ``lane_fixed``, ``lane_confidence``, ``acceleration``, ``id_front``, ``length``; ``is_bridge`` of
stitched data) and its lane-change events (``EventFrame``), so they apply to every dataset the pipeline reads.

An analysis needs several vehicles over a time window each (``GATE_ANALYSES``: the subject, the lead and lag in the
target lane, the lag's own leader). An event passes if every required vehicle passes every criterion:

1. observed: positions over the whole window, no gap above ``max_gap_s``, at most ``max_bridged_share`` of the window
   bridged; a track that begins or ends inside the window at the edge of the view or of a ramp (``track_ends``) makes
   the event *censored* (not usable, not failed), anywhere else it is a *track end* (failed);
2. no identity switch: no jump of the vehicle length above ``max_length_jump_m``;
3. no phantom: no other vehicle appears or vanishes within ``phantom_range_m`` of the subject, in its lane or the
   target lane, inside the window and away from the view edges;
4. the thresholds of the reference datasets, for every role with values: lateral sweep within 10 s at most
   ``max_lateral_sweep_m``, max |a| and max |jerk| at most ``max_abs_acc`` / ``max_abs_jerk``, at least
   ``min_confident_share`` of the samples with ``lane_confidence >= min_confidence``.

Criteria 1-3 are judged first; the reason of a failure is the first failing role and criterion in that order, so that
a structural failure (a track end, a phantom) is not hidden behind a kinematic one. A partner that does not exist
(no leader) is *absent* if the road ahead (behind) within ``absent_range_m`` is in view, else *not observed* (the event
is censored); an absent partner is a valid observation (an infinite gap), except for a partner that defines the
analysis (a follower reaction needs a follower): the event is then *not applicable*.

The thresholds and their sources are in ``trajlab/config/analysis/gate_thresholds.yaml`` (``read_gate_thresholds``).
On the reference datasets the gate passes 92-100 % of the usable events of highD and exiD and 62-78 % of NGSIM
(``docs/datasets/i24_motion.md``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

from trajlab import conventions as C

__all__ = [
    "GATE_ANALYSES",
    "GateAnalysis",
    "GateRole",
    "GateThresholds",
    "detect_gate_events",
    "evaluate_gate",
    "read_gate_thresholds",
    "spawn_vanish_rates",
    "track_ends",
]

#: The shipped thresholds with their sources.
_THRESHOLDS_FILE = Path(__file__).resolve().parents[2] / "config" / "analysis" / "gate_thresholds.yaml"
#: Window of the lateral sweep [s] (a lane change of one lane takes 3-8 s; two lanes within 10 s is a suspected switch).
SWEEP_S = 10.0
#: Jerk from the acceleration over this step [s] (robust to the sampling rate).
JERK_STEP_S = 0.4
#: Roles in the order in which the thresholds are judged.
_ROLE_ORDER = ("subject", "lead", "lag", "lag_leader")

Anchor = Literal["start", "cross"]


@dataclass(frozen=True)
class GateThresholds:
    """Thresholds of the gate (``read_gate_thresholds``; sources in ``gate_thresholds.yaml``).

    Attributes:
        max_gap_s: Longest time between two positions that counts as observed [s].
        max_bridged_share: Largest share of a window bridged by a stitching.
        view_edge_m: A track begins or ends at the edge of the view within this distance of it [m].
        ramp_edge_m: A track begins (ends) at a ramp within this distance of an on-ramp (off-ramp) zone start (end) [m].
        phantom_range_m: Range around the subject in which an appearing or vanishing vehicle breaks the scene [m].
        absent_range_m: Range ahead of (behind) the subject that must be in view for a missing partner to be absent [m].
        max_lateral_sweep_m: Largest lateral sweep within ``SWEEP_S`` [m].
        max_length_jump_m: Largest jump of the vehicle length in a window [m].
        min_confidence: A sample is lane-confident from this ``lane_confidence``.
        min_confident_share: Smallest share of lane-confident samples in a window.
        max_abs_acc: Largest |acceleration| in a window [m/s^2].
        max_abs_jerk: Largest |jerk| in a window [m/s^3].
    """

    max_gap_s: float
    max_bridged_share: float
    view_edge_m: float
    ramp_edge_m: float
    phantom_range_m: float
    absent_range_m: float
    max_lateral_sweep_m: float
    max_length_jump_m: float
    min_confidence: float
    min_confident_share: float
    max_abs_acc: float
    max_abs_jerk: float


@dataclass(frozen=True)
class GateRole:
    """A vehicle an analysis needs, and its window relative to the event's times.

    Attributes:
        name: ``subject``, ``lead`` (target-lane leader at the lateral start), ``lag`` (target-lane follower) or
            ``lag_leader`` (the lag's own leader before the change).
        start: Window start: the event time it refers to (``"start"`` = lateral start, ``"cross"`` = line crossing)
            and the offset [s].
        end: Window end, likewise.
        required: The event fails if the vehicle fails a criterion of observation (else its values are reported).
        defines: The analysis needs this vehicle to exist: if it is absent, the event is not applicable.
    """

    name: str
    start: tuple[Anchor, float]
    end: tuple[Anchor, float]
    required: bool = True
    defines: bool = False


@dataclass(frozen=True)
class GateAnalysis:
    """The event kind of one analysis (``"merge"``, ``"lane_change"`` or ``"any"``) and its roles.

    Attributes:
        kind: Event kind the analysis reads: ``"merge"``, ``"lane_change"`` or ``"any"``.
        roles: The vehicles the analysis must observe and over which window each.
    """

    kind: str
    roles: tuple[GateRole, ...] = field(default_factory=tuple)


#: The analyses and what each must observe (t_s = lateral start, t_c = line crossing).
GATE_ANALYSES = {
    # gap acceptance at on-ramps: the merger from 5 s before its lateral start (its rejected gaps) to 3 s after the
    # crossing; lead and lag in the target lane from 3 s before the start to 3 s (lead) / 5 s (lag) after
    "gap_acceptance_onramp": GateAnalysis(
        "merge",
        (
            GateRole("subject", ("start", -5.0), ("cross", 3.0)),
            GateRole("lead", ("start", -3.0), ("cross", 3.0)),
            GateRole("lag", ("start", -3.0), ("start", 5.0)),
        ),
    ),
    # discretionary lane changes and cut-ins: the same roles between main lanes
    "lane_change": GateAnalysis(
        "lane_change",
        (
            GateRole("subject", ("start", -5.0), ("cross", 3.0)),
            GateRole("lead", ("start", -3.0), ("cross", 3.0)),
            GateRole("lag", ("start", -3.0), ("start", 5.0)),
        ),
    ),
    # follower reaction: the follower from 5 s before the start (with its old leader) to 8 s after the crossing
    "follower_reaction": GateAnalysis(
        "any",
        (
            GateRole("lag", ("start", -5.0), ("cross", 8.0), defines=True),
            GateRole("lag_leader", ("start", -5.0), ("start", 0.0), defines=True),
            GateRole("subject", ("start", -3.0), ("cross", 8.0)),
        ),
    ),
    # tactical states: merger and follower from 4 s before the start to 5 s after the crossing; the follower's own
    # leader over the same window is reported
    "tactical_states": GateAnalysis(
        "merge",
        (
            GateRole("subject", ("start", -4.0), ("cross", 5.0)),
            GateRole("lag", ("start", -4.0), ("cross", 5.0), defines=True),
            GateRole("lag_leader", ("start", -4.0), ("cross", 5.0), required=False),
        ),
    ),
}


def read_gate_thresholds(path: Path | str | None = None) -> GateThresholds:
    """Read the thresholds of the gate.

    Args:
        path: YAML file with one entry per field of ``GateThresholds`` (``value``, ``source``, ``reason``); None: the
            shipped ``trajlab/config/analysis/gate_thresholds.yaml``.

    Returns:
        The thresholds.
    """
    data = yaml.safe_load(Path(path or _THRESHOLDS_FILE).read_text(encoding="utf-8"))
    names = GateThresholds.__dataclass_fields__
    return GateThresholds(**{name: float(data[name]["value"]) for name in names})


def detect_gate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Select the lane changes the gate judges: merges (lane 0 to lane 1) and changes between main lanes.

    Changes without a lateral start or a crossing, and changes the pipeline places at the end of a track at the end
    of the road (``near_road_end``), are left out.

    Args:
        events: Pipeline events (``EventFrame``: ``time_start``, ``time_cross``, ``lane_before``, ``lane_after``).

    Returns:
        The selected events with ``kind`` (``"merge"`` or ``"lane_change"``), ``t_start`` and ``t_cross``.
    """
    e = events.dropna(subset=["time_start", "time_cross", "lane_before", "lane_after"]).copy()
    if "near_road_end" in e:
        e = e[~e["near_road_end"].fillna(False).astype(bool)]
    merge = (e["lane_before"] == 0) & (e["lane_after"] == 1)
    between = (e["lane_before"] >= 1) & (e["lane_after"] >= 1) & (e["lane_before"] != e["lane_after"])
    e = e[merge | between]
    e["kind"] = np.where(e["lane_before"] == 0, "merge", "lane_change")
    e["t_start"], e["t_cross"] = pd.to_datetime(e["time_start"]), pd.to_datetime(e["time_cross"])
    return e.reset_index(drop=True)


def track_ends(
    tracks: pd.DataFrame,
    view: tuple[float, float],
    *,
    entry_zones: Sequence[tuple[float, float]] = (),
    exit_zones: Sequence[tuple[float, float]] = (),
    ramp_max_lane: int = 1,
    thresholds: GateThresholds | None = None,
) -> pd.DataFrame:
    """Return the first and last position of every track, and whether it lies at the edge of the view or of a ramp.

    Args:
        tracks: Pipeline output (``TrackFrame``).
        view: Observed ``pos_lon`` range [m].
        entry_zones: ``(lon_start, lon_end)`` [m] of on-ramp zones: a start on lane 0 or 1 within ``ramp_edge_m`` of
            the zone start is a ramp entry (a ramp roadway in view before the zone is labelled lane 0 or 1).
        exit_zones: Of off-ramp zones: an end on lane 0 or 1 within ``ramp_edge_m`` of the zone end is a ramp exit.
        ramp_max_lane: Highest lane label of a start or end at a ramp (a dataset whose ramp roadway carries main-lane
            labels, as NGSIM US-101, needs a higher value).
        thresholds: Thresholds (``view_edge_m``, ``ramp_edge_m``); None: the shipped ones.

    Returns:
        One row per track and end (``end`` = ``"first"`` / ``"last"``) with ``id``, ``datum``, ``pos_lon``, ``lane``
        and ``legitimate`` (at the view edge, at a ramp edge, or at the first or last second of the data).
    """
    th = thresholds or read_gate_thresholds()
    d = tracks.sort_values([C.ID, C.TIME], kind="stable")
    g = d.groupby(C.ID, sort=False)
    parts = []
    t_lo, t_hi = d[C.TIME].min(), d[C.TIME].max()
    for end, rows in (("first", g.head(1)), ("last", g.tail(1))):
        r = rows[[C.ID, C.TIME, C.POS_LON, C.LANE_FIXED]].rename(columns={C.LANE_FIXED: "lane"}).assign(end=end)
        lon = r[C.POS_LON].to_numpy()
        edge = (lon < view[0] + th.view_edge_m) | (lon > view[1] - th.view_edge_m)
        time_edge = (r[C.TIME] <= t_lo + pd.Timedelta(seconds=1)) | (r[C.TIME] >= t_hi - pd.Timedelta(seconds=1))
        ramp = np.zeros(len(r), dtype=bool)
        for lo, hi in entry_zones if end == "first" else exit_zones:
            edge_lon = lo if end == "first" else hi
            ramp |= (np.abs(lon - edge_lon) <= th.ramp_edge_m) & (r["lane"].to_numpy() <= ramp_max_lane)
        parts.append(r.assign(legitimate=edge | time_edge.to_numpy() | ramp))
    return pd.concat(parts, ignore_index=True)


def spawn_vanish_rates(
    tracks: pd.DataFrame,
    view: tuple[float, float],
    *,
    breaks: np.ndarray | None = None,
    break_m: float = 60.0,
    lon_range: tuple[float, float] | None = None,
    ends: pd.DataFrame | None = None,
    thresholds: GateThresholds | None = None,
) -> dict[str, float]:
    """Return the track starts (spawns) and ends (vanishes) per vehicle-km on the main lanes inside the view.

    Counted: starts and ends on lanes 1 and higher, at least ``view_edge_m`` inside the view, not legitimate
    (``track_ends``); with ``breaks``, also those farther than ``break_m`` from every camera break. The tracks are
    taken whole; with ``lon_range`` only the ends and the travel inside it count (a site in a longer view). On the
    reference datasets the rates are 0-0.015 per vehicle-km.

    Args:
        tracks: Pipeline output (``in_window`` and ``off_mainline`` are used where present).
        view: Observed ``pos_lon`` range [m].
        breaks: Camera breaks, ``pos_lon`` [m], or None.
        break_m: Distance from a break below which an end lies at the break [m].
        lon_range: ``pos_lon`` range of the site [m], or None for the whole view.
        ends: ``track_ends`` output with the site's ramp edges; None: ``track_ends`` without ramp edges.
        thresholds: Thresholds (``view_edge_m``); None: the shipped ones.

    Returns:
        ``vkm`` (vehicle-km), ``spawn_per_vkm`` and ``vanish_per_vkm``; with ``breaks`` also ``vkm_away_from_breaks``,
        ``spawn_per_vkm_away_from_breaks`` and ``vanish_per_vkm_away_from_breaks``.
    """
    th = thresholds or read_gate_thresholds()
    d = tracks
    if "off_mainline" in d:
        d = d[~d["off_mainline"].astype(bool)]
    d = d.sort_values([C.ID, C.TIME], kind="stable")
    s, k = d[C.POS_LON].to_numpy(), d[C.ID].to_numpy()
    same = np.r_[k[1:] == k[:-1], False]
    ds = np.where(same, np.r_[np.diff(s), 0.0], 0.0)
    inside = (s >= view[0] + th.view_edge_m) & (s <= view[1] - th.view_edge_m) & (d[C.LANE_FIXED].to_numpy() >= 1)
    if lon_range is not None:
        inside &= (s >= lon_range[0]) & (s <= lon_range[1])
    if "in_window" in d:
        inside &= d["in_window"].astype("boolean").fillna(True).to_numpy(dtype=bool)  # bridged rows: NaN
    vkm = np.where((ds > 0) & inside, ds, 0.0).sum() / 1000.0
    ends = track_ends(d, view, thresholds=th) if ends is None else ends
    ends = ends[~ends["legitimate"] & (ends["lane"] >= 1)]
    if lon_range is not None:
        ends = ends[ends[C.POS_LON].between(*lon_range)]
    out = {
        "vkm": float(vkm),
        "spawn_per_vkm": float((ends["end"] == "first").sum() / vkm),
        "vanish_per_vkm": float((ends["end"] == "last").sum() / vkm),
    }
    if breaks is not None and len(breaks):
        far = np.min(np.abs(ends[C.POS_LON].to_numpy()[:, None] - np.asarray(breaks)[None, :]), axis=1) > break_m
        away = inside & (np.min(np.abs(s[:, None] - np.asarray(breaks)[None, :]), axis=1) > break_m)
        vkm_away = np.where((ds > 0) & away, ds, 0.0).sum() / 1000.0
        out["vkm_away_from_breaks"] = float(vkm_away)
        out["spawn_per_vkm_away_from_breaks"] = float(((ends["end"] == "first") & far).sum() / vkm_away)
        out["vanish_per_vkm_away_from_breaks"] = float(((ends["end"] == "last") & far).sum() / vkm_away)
    return out


def evaluate_gate(
    tracks: pd.DataFrame,
    events: pd.DataFrame,
    analysis: str,
    *,
    view: tuple[float, float],
    thresholds: GateThresholds | None = None,
    ends: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply the gate of one analysis to every event of its kind.

    Args:
        tracks: Pipeline output (``TrackFrame``); rows with ``off_mainline`` are left out.
        events: ``detect_gate_events`` output.
        analysis: Key of ``GATE_ANALYSES``.
        view: Observed ``pos_lon`` range [m].
        thresholds: Thresholds; None: the shipped ones. With infinite kinematic, sweep and zero confidence
            thresholds the result holds the reference distributions of the values.
        ends: ``track_ends`` output with the ramp edges of the site; None: ``track_ends`` without ramp edges.

    Returns:
        One row per event: ``event`` (``"<id>@<lateral start, s>"``), ``kind``, ``t_start``, ``lane_before``,
        ``lane_after``, per role its status and values (``<role>_status``, ``<role>_max_gap_s``,
        ``<role>_bridged_share``, ``<role>_lateral_sweep_m``, ``<role>_length_jump_m``, ``<role>_confident_share``,
        ``<role>_max_abs_acc``, ``<role>_max_abs_jerk``), ``phantoms``, ``reason`` (``"ok"``, ``"censored"``,
        ``"not_applicable"``, ``"scene:phantom"`` or ``"<role>:<criterion>"``) and ``passes``.

    Raises:
        KeyError: If ``analysis`` is not a key of ``GATE_ANALYSES``.
    """
    if analysis not in GATE_ANALYSES:
        raise KeyError(f"analysis must be one of {sorted(GATE_ANALYSES)}, got {analysis!r}")
    th = thresholds or read_gate_thresholds()
    # 1-3: observation, identity, phantoms (the reference thresholds open)
    observation = replace(th, max_abs_acc=np.inf, max_abs_jerk=np.inf, min_confident_share=0.0,
                          max_lateral_sweep_m=np.inf)  # fmt: skip
    flags = _observation_flags(tracks, events, GATE_ANALYSES[analysis], view, observation, ends)
    # 4: the thresholds of the reference datasets
    return _apply_thresholds(flags, th)


class _Index:
    """Tracks as arrays per vehicle for fast window queries.

    Args:
        tracks: Pipeline tracks (``TrackFrame``), stitched or not.
    """

    def __init__(self, tracks: pd.DataFrame) -> None:
        # stitched vehicles repeat times where two fragments overlap: keep the first position of each time
        d = tracks.sort_values([C.ID, C.TIME], kind="stable").drop_duplicates([C.ID, C.TIME])
        self.t = d[C.TIME].to_numpy().astype("datetime64[ns]").astype(np.int64) / 1e9
        self.s = d[C.POS_LON].to_numpy(dtype=float)
        self.lat = d[C.POS_LAT].to_numpy(dtype=float)
        self.lane = d[C.LANE_FIXED].to_numpy(dtype=float)
        self.conf = d[C.LANE_CONFIDENCE].to_numpy(dtype=float) if C.LANE_CONFIDENCE in d else np.ones(len(d))
        self.acc = d[C.ACCELERATION].to_numpy(dtype=float)
        self.length = d[C.LENGTH].to_numpy(dtype=float) if C.LENGTH in d else np.zeros(len(d))
        self.bridge = d["is_bridge"].to_numpy(dtype=bool) if "is_bridge" in d else np.zeros(len(d), dtype=bool)
        self.front = d[C.ID_FRONT].to_numpy() if C.ID_FRONT in d else np.full(len(d), np.nan)
        ids = d[C.ID].to_numpy()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        self.span = dict(zip(ids[starts], zip(starts, np.r_[starts[1:], len(ids)])))

    def rows(self, vid: Any, t0: float, t1: float) -> slice | None:  # Any: vehicle id
        """Return the rows of vehicle ``vid`` in ``[t0, t1)`` [s] (the sample at ``t1`` excluded), None if unknown.

        Args:
            vid: Vehicle ID.
            t0: Start of the window [s].
            t1: End of the window [s], excluded.

        Returns:
            The rows of the arrays, or None if the vehicle is not in the tracks.
        """
        if vid not in self.span:
            return None
        a, b = self.span[vid]
        i, j = np.searchsorted(self.t[a:b], [t0, t1])
        return slice(a + i, a + j)

    def bounds(self, vid: Any) -> tuple[float, float, float, float]:  # Any: vehicle id
        """Return first and last time [s] and position [m] of vehicle ``vid``.

        Args:
            vid: Vehicle ID (one of the tracks).

        Returns:
            First time [s], last time [s], first ``pos_lon`` [m], last ``pos_lon`` [m].
        """
        a, b = self.span[vid]
        return self.t[a], self.t[b - 1], self.s[a], self.s[b - 1]

    def s_at(self, vid: Any, t: float) -> float:  # Any: vehicle id
        """Return ``pos_lon`` [m] of vehicle ``vid`` at time ``t`` [s] (linear between samples).

        Args:
            vid: Vehicle ID (one of the tracks).
            t: Time [s].

        Returns:
            ``pos_lon`` [m] at ``t``.
        """
        a, b = self.span[vid]
        return float(np.interp(t, self.t[a:b], self.s[a:b]))


def _jerk(t: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Return |jerk| [m/s^3] from the acceleration over ``JERK_STEP_S``."""
    if len(t) < 3:
        return np.zeros(0)
    grid = np.arange(t[0], t[-1], JERK_STEP_S / 2)
    ag = np.interp(grid, t, a)
    jerk: np.ndarray = np.abs(ag[2:] - ag[:-2]) / JERK_STEP_S
    return jerk


def _vehicle_checks(
    ix: _Index, vid: Any, t0: float, t1: float, legit: dict[tuple[Any, str], bool], th: GateThresholds
) -> dict[str, Any]:
    """Return the criteria of one vehicle over ``[t0, t1]``; ``legit`` maps ``(vid, end)`` to a legitimate end."""
    first, last, _, _ = ix.bounds(vid)
    begins, ends = first > t0 + th.max_gap_s, last < t1 - th.max_gap_s
    if begins or ends:
        at_edge = (not begins or legit.get((vid, "first"), False)) and (not ends or legit.get((vid, "last"), False))
        return {"status": "censored" if at_edge else "track_end"}
    r = ix.rows(vid, t0, t1)
    t = ix.t[r]
    if len(t) < 2:
        return {"status": "track_end"}
    gaps = np.diff(t)
    bridged = float(ix.bridge[r].mean())
    rolling = pd.Series(ix.lat[r], index=pd.to_datetime(t, unit="s")).rolling(f"{SWEEP_S:g}s", min_periods=2)
    sweep = float(np.nanmax((rolling.max() - rolling.min()).to_numpy(), initial=0.0))
    length = ix.length[r]
    out: dict[str, Any] = {
        "status": "ok",
        "max_gap_s": float(gaps.max()),
        "bridged_share": bridged,
        "lateral_sweep_m": sweep,
        "length_jump_m": float(np.nanmax(np.abs(np.diff(length)))) if len(length) > 1 else 0.0,
        "confident_share": float((ix.conf[r] >= th.min_confidence).mean()),
        "max_abs_acc": float(np.nanmax(np.abs(ix.acc[r]))),
        "max_abs_jerk": float(np.nanmax(_jerk(t, ix.acc[r]), initial=0.0)),
    }
    out["observed"] = out["max_gap_s"] <= th.max_gap_s and bridged <= th.max_bridged_share
    out["no_switch"] = sweep <= th.max_lateral_sweep_m and out["length_jump_m"] <= th.max_length_jump_m
    out["lane_confident"] = out["confident_share"] >= th.min_confident_share
    out["plausible"] = out["max_abs_acc"] <= th.max_abs_acc and out["max_abs_jerk"] <= th.max_abs_jerk
    return out


def _observation_flags(
    tracks: pd.DataFrame,
    events: pd.DataFrame,
    spec: GateAnalysis,
    view: tuple[float, float],
    th: GateThresholds,
    ends: pd.DataFrame | None,
) -> pd.DataFrame:
    """Return the per-event flags of criteria 1-3 with every role's values (one row per event of the kind)."""
    if "off_mainline" in tracks:  # positions off the main carriageway (ramp roadways) carry no lanes or kinematics
        tracks = tracks[~tracks["off_mainline"].astype(bool)]
    ix = _Index(tracks)
    ends = track_ends(tracks, view, thresholds=th) if ends is None else ends
    legit = dict(zip(zip(ends[C.ID], ends["end"]), ends["legitimate"]))
    phantoms = ends[~ends["legitimate"]].copy()
    phantoms["t"] = phantoms[C.TIME].to_numpy().astype("datetime64[ns]").astype(np.int64) / 1e9
    phantoms = phantoms.sort_values("t")
    pt = phantoms["t"].to_numpy()
    ev = events if spec.kind == "any" else events[events["kind"] == spec.kind]
    rows = []
    e: Any  # a row of ``itertuples``: the stubs type its fields as any scalar, not as the event columns
    for e in ev.itertuples(index=False):
        times = {"start": pd.Timestamp(e.t_start).value / 1e9, "cross": pd.Timestamp(e.t_cross).value / 1e9}
        row: dict[str, Any] = {"event": f"{e.id}@{times['start']:.1f}", "kind": e.kind, "t_start": e.t_start,
                               "lane_before": e.lane_before, "lane_after": e.lane_after}  # fmt: skip
        reason = "ok"
        partner = {"subject": e.id, "lead": getattr(e, "id_front_lc", np.nan), "lag": getattr(e, "id_rear_lc", np.nan)}
        lag = partner["lag"]
        if pd.notna(lag) and lag in ix.span:
            r = ix.rows(lag, times["start"] - 3.0, times["start"] - 0.5)
            leaders = pd.Series(ix.front[r]).dropna() if r is not None else pd.Series(dtype=float)
            partner["lag_leader"] = leaders.mode().iloc[0] if len(leaders) else np.nan
        else:
            partner["lag_leader"] = np.nan
        for role in spec.roles:
            t0, t1 = times[role.start[0]] + role.start[1], times[role.end[0]] + role.end[1]
            vid = partner[role.name]
            if pd.isna(vid) or vid not in ix.span:
                s_sub = ix.s_at(e.id, times["start"]) if e.id in ix.span else np.nan
                ahead = role.name in ("lead", "lag_leader")
                in_view = (s_sub + th.absent_range_m <= view[1]) if ahead else (s_sub - th.absent_range_m >= view[0])
                status = "absent" if in_view else "not_observed"
                row[f"{role.name}_status"] = status
                if role.required and reason == "ok":
                    if status == "not_observed":
                        reason = "censored"
                    elif role.defines:
                        reason = "not_applicable"
                continue
            c = _vehicle_checks(ix, vid, t0, t1, legit, th)
            for key, value in c.items():
                row[f"{role.name}_{key}"] = value
            if c["status"] != "ok":
                if role.required and reason == "ok":
                    reason = "censored" if c["status"] == "censored" else f"{role.name}:track_end"
                continue
            for crit in ("observed", "no_switch", "lane_confident", "plausible"):
                if not c[crit] and role.required and reason == "ok":
                    reason = f"{role.name}:{crit}"
        # phantoms: appearing or vanishing vehicles near the subject, in its lane or the target lane
        t0 = min(times[r.start[0]] + r.start[1] for r in spec.roles)
        t1 = max(times[r.end[0]] + r.end[1] for r in spec.roles)
        i, j = np.searchsorted(pt, [t0, t1])
        near = phantoms.iloc[i:j]
        near = near[near["lane"].isin([e.lane_before, e.lane_after]) & (near[C.ID] != e.id)]
        n_phantom = 0
        if len(near) and e.id in ix.span:
            s_near = np.array([ix.s_at(e.id, tt) for tt in near["t"]])
            n_phantom = int((np.abs(near[C.POS_LON].to_numpy() - s_near) <= th.phantom_range_m).sum())
        row["phantoms"] = n_phantom
        if n_phantom and reason == "ok":
            reason = "scene:phantom"
        row["reason"] = reason
        row["passes"] = reason == "ok"
        rows.append(row)
    return pd.DataFrame(rows)


def _apply_thresholds(flags: pd.DataFrame, th: GateThresholds) -> pd.DataFrame:
    """Apply the sweep, kinematic and lane-confidence thresholds to every role with values, after criteria 1-3."""
    if flags.empty:
        return flags
    ok = flags["passes"].to_numpy().copy()
    reason = flags["reason"].to_numpy().astype(object).copy()
    for role in _ROLE_ORDER:
        acc, jerk, conf, sweep = (flags.get(f"{role}_{k}") for k in
                                  ("max_abs_acc", "max_abs_jerk", "confident_share", "lateral_sweep_m"))  # fmt: skip
        if acc is None or jerk is None or sweep is None:
            continue
        switch = (sweep > th.max_lateral_sweep_m).to_numpy()
        reason = np.where(ok & switch, f"{role}:no_switch", reason)
        ok &= ~switch
        kin = ~((acc > th.max_abs_acc) | (jerk > th.max_abs_jerk)).to_numpy()
        lane = ~(conf < th.min_confident_share).to_numpy() if conf is not None else np.ones(len(flags), bool)
        reason = np.where(ok & ~kin, f"{role}:plausible", reason)
        ok &= kin
        reason = np.where(ok & ~lane, f"{role}:lane_confident", reason)
        ok &= lane
    return flags.assign(passes=ok, reason=reason)
