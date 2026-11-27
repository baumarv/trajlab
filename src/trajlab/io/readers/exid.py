# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""exiD reader and lanelet-to-lane ground truth.

The readers return *raw* positions only (UTM coordinates, time, id, length,
width, class) and never the dataset's own speeds or accelerations, so the
pipeline processes them like any other recording. Next to the positions they
keep the dataset's lane information, from which ``exid_ground_truth``
derives a lane label in the pipeline's convention (0 = auxiliary lane, 1 =
rightmost main lane, increasing to the left, -1 = not evaluated).

Main functions: ``read_exid``, ``map_exid_lanes``, ``exid_ground_truth`` and ``exid_evaluation_case``.

Data locations come from environment variables (never hard-coded):
``TRAJLAB_EXID_DIR`` is the root of exiD v2.x (contains ``data/``).

exiD ground truth
-----------------
exiD gives every sample the *lanelet* it is on (``laneletId``; a lanelet is
a short piece of one lane from the HD map) and flags lanelet changes that are
lane changes (``laneChange = 1``). The conversion:

1. **Lateral order**: along the road, in 10 m bins of ``pos_lon``, every
   lanelet has a median lateral position. The projected ``pos_lat`` is used;
   the road-edge alignment of Step 2 only shifts each bin as a whole, so the
   order within a bin is the same as with aligned positions.
2. **Main lanes**: per bin, lanelets closer than 1.5 m are one lane, and
   only the leftmost block of lanes without a gap of more than 6 m is the
   carriageway (lanes beyond such a gap belong to another road, e.g. a
   parallel connector, and are not evaluated). The number of main lanes is
   the lane count of the carriageway found in (almost) every bin (10 %
   quantile). In each bin the leftmost lanes are the main lanes, numbered
   from the right (1 = rightmost). A lanelet right
   of lane 1 within 1.5 lane widths is the auxiliary lane 0; the bins where
   it exists form the auxiliary-lane zones of the site configuration.
   Lanelets farther right (ramps that leave the carriageway) are not
   evaluated (-1). Every lanelet keeps the label it has in most of its bins.
3. **Ambiguity**: if two lanelets with different labels overlap laterally
   (their 10-90 % ranges of ``pos_lat`` intersect) in more than 5 % of the
   bins, the mapping is ambiguous and the recording (direction) is
   excluded. Directions with fewer than two main lanes (ramps or connectors
   seen without their carriageway) are excluded as well.

(exiD's ``laneChange`` flag would allow chaining lanelets into lanes, but at
merges and splits exiD links lanelets of different lanes without a lane
change, which merged on-ramps into lane 1; the per-bin order avoids that.)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab import env as tl_env
from trajlab.io.readers.base import _orientation

logger = logging.getLogger(__name__)

EXID_ENV = "TRAJLAB_EXID_DIR"
EXID_CRS = "EPSG:25832"
#: Column of the exiD lanelet id.
LANELET = "lanelet_id"
#: Column of exiD's ``laneChange`` flag.
LANELET_LANE_CHANGE = "lanelet_lane_change"
#: Column of the derived lane ground truth.
GT_LANE = C.LANE_GT
#: Time of frame 0: exiD gives no absolute time, so a fixed placeholder date keeps the timestamps reproducible.
EXID_BASE_TIMESTAMP = pd.Timestamp("2020-01-01")


def exid_dir(base_dir: Path | str | None = None) -> Path | None:
    """Return the exiD root folder.

    Args:
        base_dir: exiD root; None: the environment variable ``TRAJLAB_EXID_DIR``.

    Returns:
        The root as a ``Path``, or None if neither is set or the folder has no ``data/`` subfolder.
    """
    base = base_dir or tl_env.get(EXID_ENV)
    if not base:
        return None
    path = Path(base)
    return path if (path / "data").is_dir() else None


def exid_recordings(base_dir: Path | str | None = None) -> pd.DataFrame:
    """Return the recording metadata (``recordingMeta``) of all exiD recordings with a tracks file.

    Args:
        base_dir: exiD root; None: ``TRAJLAB_EXID_DIR``.

    Returns:
        One row per recording with the columns of exiD's ``*_recordingMeta.csv``; empty if exiD is not found.
    """
    root = exid_dir(base_dir)
    if root is None:
        return pd.DataFrame()
    rows = []
    for meta in sorted((root / "data").glob("*_recordingMeta.csv")):
        rec = meta.name.split("_")[0]
        if (root / "data" / f"{rec}_tracks.csv").exists():
            rows.append(pd.read_csv(meta).iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def read_exid(
    recording_id: int,
    base_dir: Path | str | None = None,
    base_timestamp: pd.Timestamp = EXID_BASE_TIMESTAMP,
) -> gpd.GeoDataFrame:
    """Read the raw positions of one exiD recording (no dataset kinematics).

    Samples without a lanelet are dropped (a few in recordings 46, 55, 56).

    Args:
        recording_id: exiD recording number.
        base_dir: exiD root; defaults to ``TRAJLAB_EXID_DIR``.
        base_timestamp: Timestamp of frame 0 (exiD gives no absolute time).

    Returns:
        GeoDataFrame in EPSG:25832 with ``id``, ``datum``, ``utm_x``, ``utm_y`` [m], ``geometry`` (bounding-box
        centre), ``length`` / ``width`` [m], ``class`` (exiD label), ``orientation`` (+1 / -1: sign of the track
        displacement along the principal axis of all positions), ``lanelet_id`` and ``lanelet_lane_change`` (exiD
        ``laneChange``); ``attrs`` ``recording_id``, ``location_id`` and ``frame_rate``.

    Raises:
        FileNotFoundError: If the exiD root is not found.
    """
    root = exid_dir(base_dir)
    if root is None:
        raise FileNotFoundError(f"exiD not found (set {EXID_ENV})")
    rec = f"{int(recording_id):02d}"
    meta = pd.read_csv(root / "data" / f"{rec}_recordingMeta.csv").iloc[0]
    tracks_meta = pd.read_csv(root / "data" / f"{rec}_tracksMeta.csv")
    cols = ["trackId", "frame", "xCenter", "yCenter", "laneletId", "laneChange"]
    tracks = pd.read_csv(root / "data" / f"{rec}_tracks.csv", usecols=cols)
    # a few samples of some recordings have no lanelet (46, 55, 56: 5 of 1.9 M rows in 46); they cannot be cast to
    # int and carry no lane, so they are dropped
    missing = tracks["laneletId"].isna() | tracks["laneChange"].isna()
    if missing.any():
        logger.info(f"exiD {rec}: {int(missing.sum())} samples without a lanelet dropped")
        tracks = tracks[~missing]
    tracks = tracks.merge(tracks_meta[["trackId", "length", "width", "class"]], on="trackId", how="left")
    tracks = tracks.sort_values(["trackId", "frame"]).reset_index(drop=True)

    utm_x = tracks["xCenter"].to_numpy() + float(meta["xUtmOrigin"])
    utm_y = tracks["yCenter"].to_numpy() + float(meta["yUtmOrigin"])
    df = pd.DataFrame(
        {
            C.ID: tracks["trackId"].astype(np.int64),
            C.TIME: base_timestamp + pd.to_timedelta(tracks["frame"] / float(meta["frameRate"]), unit="s"),
            C.UTM_X: utm_x,
            C.UTM_Y: utm_y,
            C.LENGTH: tracks["length"].astype(float),
            C.WIDTH: tracks["width"].astype(float),
            C.CLASS: tracks["class"].astype(str),
            C.ORIENTATION: _orientation(tracks["trackId"], utm_x, utm_y),
            LANELET: tracks["laneletId"].astype(np.int64),
            LANELET_LANE_CHANGE: tracks["laneChange"].astype(np.int64),
        }
    )
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(utm_x, utm_y), crs=EXID_CRS)
    gdf.attrs["recording_id"] = int(recording_id)
    gdf.attrs["location_id"] = int(meta["locationId"])
    gdf.attrs["frame_rate"] = float(meta["frameRate"])
    return gdf


def lanelet_chains(df: pd.DataFrame) -> dict[int, int]:
    """Map every lanelet to a chain id: lanelets joined by lanelet changes without lane change (union-find).

    Args:
        df: ``read_exid`` rows with ``id``, ``datum``, ``lanelet_id`` and ``lanelet_lane_change``.

    Returns:
        Dict lanelet id -> chain id (the smallest lanelet id of the chain).
    """
    d = df[[C.ID, C.TIME, LANELET, LANELET_LANE_CHANGE]].sort_values([C.ID, C.TIME])
    prev = d.groupby(C.ID)[LANELET].shift()
    step = prev.notna() & (prev != d[LANELET]) & (d[LANELET_LANE_CHANGE] == 0)
    parent = {int(x): int(x) for x in d[LANELET].unique()}

    def find(x: int) -> int:
        """Return the root of ``x`` in the union-find forest, halving the path on the way.

        Args:
            x: Lanelet id.

        Returns:
            The root lanelet id of the chain ``x`` belongs to.
        """
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(prev[step].astype(int), d.loc[step, LANELET].astype(int)):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {x: find(x) for x in parent}


@dataclass
class LaneMapping:
    """Result of the lanelet-to-lane conversion of one recording and direction.

    Attributes:
        chain_lane: Chain id -> lane label (-1 = not evaluated); ``map_exid_lanes`` uses the lanelets as chains, so
            this equals ``lanelet_lane``.
        lanelet_lane: Lanelet id -> lane label.
        n_main_lanes: Number of main lanes.
        zones: Auxiliary-lane zones as dicts (``lon_start``, ``lon_end`` [m] in ``pos_lon``, ``kind``).
        ambiguous_share: Share (0-1) of bins with a lateral overlap of two lanelets with different labels.
        excluded: True if the mapping is ambiguous (share above the limit) or has fewer than two main lanes.
        reason: Why the recording was excluded (empty otherwise). Defaults to "".
        profile: Per bin and lanelet: ``bin``, ``chain``, ``median``, ``p10``, ``p90`` [m] of ``pos_lat``, ``n`` and
            ``group`` (for the validation plot). Defaults to an empty DataFrame.
    """

    chain_lane: dict[int, int]
    lanelet_lane: dict[int, int]
    n_main_lanes: int
    zones: list[dict[str, Any]]
    ambiguous_share: float
    excluded: bool
    reason: str = ""
    profile: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)


def map_exid_lanes(
    projected: pd.DataFrame,
    bin_m: float = 10.0,
    min_points: int = 20,
    main_quantile: float = 0.1,
    max_ambiguous_share: float = 0.05,
    aux_max_offset_lanes: float = 1.5,
    same_lane_gap_m: float = 1.5,
    max_lane_gap_m: float = 6.0,
) -> LaneMapping:
    """Derive lane labels from exiD lanelets for one direction (see the module docstring).

    Per bin, the lanelets present (at least ``min_points`` samples) are
    ordered by their median lateral position. The number of main lanes is a
    low quantile (``main_quantile``) of the lane count of the carriageway per bin, i.e. the
    lanes present along (almost) the whole section. In every bin the
    ``n_main`` leftmost lanes are the main lanes ``n_main`` ... 1; a
    lanelet right of lane 1 is the auxiliary lane 0 if its median lies less
    than ``aux_max_offset_lanes`` lane widths right of lane 1, else it is
    not evaluated (-1, a ramp leaving the carriageway). Each lanelet finally
    gets the label it has in most of its bins.

    Args:
        projected: Rows of one direction with ``pos_lon``, ``pos_lat`` [m] (projected, aligned or not) and
            ``lanelet_id``.
        bin_m: Bin length along ``pos_lon`` [m].
        min_points: Minimum samples of a lanelet in a bin.
        main_quantile: Quantile (0-1) of the carriageway lane count per bin taken as the number of main lanes.
        max_ambiguous_share: Maximum share (0-1) of bins with a lateral overlap of two lanelets with different
            labels.
        aux_max_offset_lanes: Maximum distance of an auxiliary lanelet right of lane 1, in lane widths (the median
            spacing of the main lanes, 3.75 m with a single main lane).
        same_lane_gap_m: Lanelets of one bin whose medians are closer than this [m] are pieces of the same lane
            (predecessor and successor meeting inside the bin).
        max_lane_gap_m: Lanes farther apart than this [m] belong to different roads; only the leftmost block of
            adjacent lanes is the carriageway, lanes beyond the gap are not evaluated.

    Returns:
        A ``LaneMapping`` (``chain_lane`` holds the lanelet labels too). The first and last bin are left out
        (points beyond the ends of the reference line are projected onto them). Without enough samples: an
        excluded mapping with ``n_main_lanes = 0`` and ``ambiguous_share = NaN``.
    """
    d = projected[[C.POS_LON, C.POS_LAT, LANELET]].copy()
    d["bin"] = (d[C.POS_LON] // bin_m).astype(int)
    d = d[(d["bin"] > d["bin"].min()) & (d["bin"] < d["bin"].max())]
    prof = d.groupby(["bin", LANELET])[C.POS_LAT].agg(
        median="median", p10=lambda s: s.quantile(0.1), p90=lambda s: s.quantile(0.9), n="size"
    )
    prof = prof[prof["n"] >= min_points].reset_index().rename(columns={LANELET: "chain"})
    n_bins = int(prof["bin"].nunique())
    # Lane groups per bin: lanelets with medians closer than same_lane_gap_m are one lane.
    prof = prof.sort_values(["bin", "median"], ascending=[True, False])
    new_group = ~prof["bin"].eq(prof["bin"].shift()) | ((prof["median"].shift() - prof["median"]) > same_lane_gap_m)
    prof["group"] = new_group.cumsum()
    groups = prof.groupby(["bin", "group"])["median"].median().reset_index()
    # Carriageway: the leftmost block of lane groups without a gap > max_lane_gap_m.
    groups = groups.sort_values(["bin", "median"], ascending=[True, False])
    gap = groups["median"].shift() - groups["median"]
    first = ~groups["bin"].eq(groups["bin"].shift())
    groups["block"] = (first | (gap > max_lane_gap_m)).astype(int)
    groups["block"] = groups.groupby("bin")["block"].cumsum()
    carriageway = groups[groups["block"] == 1]
    counts = carriageway.groupby("bin").size()
    n_main = int(np.floor(counts.quantile(main_quantile))) if len(counts) else 0
    if n_main < 1:
        return LaneMapping({}, {}, 0, [], np.nan, True, "no lanelets with enough samples", prof)

    labels = []
    widths = []
    for b, g in groups.groupby("bin"):
        g = g.sort_values("median", ascending=False)
        on_road = (g["block"] == 1).to_numpy()
        if on_road.sum() < n_main:
            continue
        med = g["median"].to_numpy()
        bin_lab = np.full(len(g), -1)
        bin_lab[:n_main] = np.arange(n_main, 0, -1)
        bin_lab[~on_road] = -2  # beyond a gap: another road, never auxiliary
        if n_main > 1:
            widths.append(float(np.median(-np.diff(med[:n_main]))))
        group_label = dict(zip(g["group"], bin_lab))
        group_offset = dict(zip(g["group"], med[n_main - 1] - med))
        members = prof[prof["bin"] == b]
        labels.append(pd.DataFrame({"bin": b, "chain": members["chain"].to_numpy(),
                                    "label": members["group"].map(group_label).to_numpy(),
                                    "offset": members["group"].map(group_offset).to_numpy()}))  # fmt: skip
    lane_width = float(np.median(widths)) if widths else 3.75
    lab = pd.concat(labels, ignore_index=True)
    right = lab["label"] == -1
    lab.loc[right & (lab["offset"] < aux_max_offset_lanes * lane_width), "label"] = 0
    lab.loc[lab["label"] == -2, "label"] = -1
    lanelet_lane = cast(dict[int, int], lab.groupby("chain")["label"].agg(lambda s: int(s.mode().iloc[0])).to_dict())
    for lanelet in d[LANELET].unique():
        lanelet_lane.setdefault(int(lanelet), -1)

    zone_bins = np.unique(lab.loc[lab["chain"].map(lanelet_lane) == 0, "bin"])
    zones = []
    if len(zone_bins):
        for run in np.split(zone_bins, np.flatnonzero(np.diff(zone_bins) > 1) + 1):
            zones.append({"lon_start": float(run[0] * bin_m), "lon_end": float((run[-1] + 1) * bin_m),
                          "kind": "acceleration"})  # fmt: skip

    # Ambiguity: two lanelets with different (evaluated) labels overlapping laterally in one bin.
    p = prof.assign(label=prof["chain"].map(lanelet_lane))
    p = p[p["label"] >= 0].sort_values(["bin", "median"])
    same_bin = p["bin"].eq(p["bin"].shift())
    overlap = same_bin & (p["label"] != p["label"].shift()) & (p["p10"] < p["p90"].shift())
    ambiguous_share = float(p.loc[overlap, "bin"].nunique() / max(n_bins, 1))
    excluded = ambiguous_share > max_ambiguous_share
    reason = f"lateral overlap of lanes in {ambiguous_share:.1%} of the bins" if excluded else ""
    if n_main < 2:
        excluded = True
        reason = (reason + "; " if reason else "") + f"only {n_main} main lane (not a motorway carriageway)"
    return LaneMapping(lanelet_lane, lanelet_lane, n_main, zones, ambiguous_share, excluded, reason, prof)


def exid_ground_truth(out: pd.DataFrame, mapping: LaneMapping) -> pd.DataFrame:
    """Return the lane ground truth for the rows of a pipeline output (needs ``lanelet_id`` carried through).

    Rows whose lanelet is not evaluated, or that lie in an auxiliary lanelet outside every zone (only checked if
    ``out`` has ``pos_lon``), get -1.

    Args:
        out: Rows with ``id``, ``datum``, ``lanelet_id`` and optionally ``pos_lon`` [m].
        mapping: Result of ``map_exid_lanes`` for the same recording and direction.

    Returns:
        DataFrame with ``id``, ``datum`` and ``lane_gt``, one row per row of ``out``.
    """
    lane = out[LANELET].map(mapping.lanelet_lane).fillna(-1).astype(int)
    if mapping.zones and C.POS_LON in out.columns:
        in_zone = np.zeros(len(out), dtype=bool)
        for z in mapping.zones:
            in_zone |= ((out[C.POS_LON] >= z["lon_start"]) & (out[C.POS_LON] <= z["lon_end"])).to_numpy()
        lane = lane.where(~((lane == 0) & ~in_zone), -1)
    return pd.DataFrame({C.ID: out[C.ID].to_numpy(), C.TIME: out[C.TIME].to_numpy(), GT_LANE: lane.to_numpy()})


def exid_evaluation_case(
    recording_id: int,
    direction: int,
    base_dir: Path | str | None = None,
    ref_smoothing: float = 1.0,
    min_evaluated_share: float = 0.5,
    min_samples: int = 50,
) -> dict[str, Any]:
    """Assemble everything needed to evaluate the pipeline on one exiD recording and direction.

    The reference line comes from ``estimate_ref_lines(..., rms_tolerance_m=sqrt(ref_smoothing))`` (default 1,
    i.e. an RMS deviation of about 1 m from the binned median trajectory; looser settings are too loose for the
    short, curved exiD sections). The input is cropped to the
    carriageway, as a user of a single-carriageway pipeline would crop the
    recording: only samples on an evaluated lane (main lanes, auxiliary lane
    inside its zone) are kept, of vehicles with at least
    ``min_evaluated_share`` of their samples there and at least
    ``min_samples`` samples left. Samples on ramps beyond the gore or on a
    parallel road would otherwise pull the road-edge alignment of Step 2.
    If the first mapping is not excluded, the reference line, the mapping and the crop are computed a second time
    from the carriageway samples only.

    Args:
        recording_id: exiD recording.
        direction: +1 or -1 (``orientation`` of ``read_exid``).
        base_dir: exiD root; defaults to ``TRAJLAB_EXID_DIR``.
        ref_smoothing: Square of the RMS tolerance [m^2] of the reference line (see above).
        min_evaluated_share: Minimum share (0-1) of evaluated samples per vehicle.
        min_samples: Minimum evaluated samples per vehicle.

    Returns:
        Dict with ``gdf`` (cropped raw input), ``ref_line``, ``mapping`` (``LaneMapping``), ``config`` (nested
        site-config dict: ``n_main_lanes`` and auxiliary-lane zones from the mapping), ``vehicles_dropped`` and
        ``recording`` / ``location`` / ``direction`` (``"pos"`` or ``"neg"``).
    """
    from trajlab.processing.reference_line.reference_line import estimate_ref_lines
    from trajlab.processing.reference_line.projection import project_onto_centerline

    raw = read_exid(recording_id, base_dir)
    refs = estimate_ref_lines(raw, rms_tolerance_m=np.sqrt(ref_smoothing))
    ref = refs[0] if direction > 0 else refs[1]
    sub = raw[raw[C.ORIENTATION] == direction]
    proj = project_onto_centerline(sub, ref)
    mapping = map_exid_lanes(proj)
    gt = exid_ground_truth(proj, mapping)
    if not mapping.excluded:
        # Second pass: reference line from the carriageway samples only (the longest tracks of the whole
        # recording may lie on a connector road), then mapping and crop again with it.
        on_road = (gt[GT_LANE] >= 0).to_numpy()
        refs2 = estimate_ref_lines(sub[on_road], rms_tolerance_m=np.sqrt(ref_smoothing))
        ref2 = refs2[0] if direction > 0 else refs2[1]
        if ref2 is not None:
            ref = ref2
            proj = project_onto_centerline(sub, ref)
            mapping = map_exid_lanes(proj)
            gt = exid_ground_truth(proj, mapping)
    on_road = (gt[GT_LANE] >= 0).to_numpy()
    share = pd.Series(on_road).groupby(gt[C.ID].to_numpy()).mean()
    keep = share[share >= min_evaluated_share].index
    rows = sub[on_road & sub[C.ID].isin(keep).to_numpy()]
    counts = rows.groupby(C.ID).size()
    rows = rows[rows[C.ID].isin(counts[counts >= min_samples].index)]
    config = {"lanes": {"n_main_lanes": max(mapping.n_main_lanes, 1), "auxiliary_lane_zones": mapping.zones}}
    return {
        "gdf": rows.copy(),
        "ref_line": ref,
        "mapping": mapping,
        "config": config,
        "vehicles_dropped": int(sub[C.ID].nunique() - len(keep)),
        "recording": int(recording_id),
        "location": raw.attrs["location_id"],
        "direction": "pos" if direction > 0 else "neg",
    }
