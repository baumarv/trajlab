# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION from a window to lanes on the main carriageway: preparation, optional stitching, run, settling labels.

Main function: ``run_i24motion``. The steps, each a public function of ``trajlab.datasets.i24`` (or of
``trajlab.experimental.i24_stitching``):

1. the lateral table: the shipped table of the window's traffic state, or one estimated on the window;
2. ``run_i24motion_preparation``: other carriageway, positions off the band, lateral correction, median-side cut,
   duplicates;
3. with ``stitching="experimental"``: ``stitch_i24motion`` (N2v3_K) and ``compute_i24motion_bridges``;
4. ``detect_i24motion_off_mainline``: ramps and auxiliary lanes set apart; the pipeline (``run_pipeline_detailed``
   with the preset ``i24_motion``) runs on the main carriageway, in time chunks;
5. ``compute_i24motion_edge_labels`` (the settling at fragment ends), the positions off the main carriageway appended
   without a lane, and ``detect_i24motion_off_coverage``.

The stitching runs here, before the pipeline, and not in ``trajlab.processing``: the pipeline's own stitching step
stays off in the preset.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Literal

import geopandas as gpd
import pandas as pd

from trajlab import conventions as C
from trajlab.config import PipelineConfig
from trajlab.config.loader import load_preset, preset_dict
from trajlab.datasets.i24.lateral import (
    estimate_i24motion_lateral_offsets,
    estimate_i24motion_window_state,
    read_i24motion_reference_table,
)
from trajlab.datasets.i24.preparation import (
    compute_i24motion_edge_labels,
    detect_i24motion_off_coverage,
    detect_i24motion_off_mainline,
    detect_i24motion_other_carriageway,
    run_i24motion_preparation,
)
from trajlab.io.readers.i24_motion_day import compute_i24motion_mm
from trajlab.processing.pipeline import PipelineResult, run_pipeline_detailed

__all__ = [
    "COVERAGE_SECTION_M",
    "HALO_S",
    "OFF_MAINLINE",
    "I24MotionOptions",
    "I24MotionResult",
    "run_i24motion",
]

#: Overlap of two time chunks of the run [s]: longer than the 9-10 s median fragment of the provider data and the 2-s
#: windows of the measures, so that every vehicle owned by a chunk has its neighbours.
HALO_S = 30.0
#: Section length of ``detect_i24motion_off_coverage`` [m].
COVERAGE_SECTION_M = 100.0
#: Column of the output that marks the positions off the main carriageway (no lane).
OFF_MAINLINE = "off_mainline"


@dataclass(frozen=True)
class I24MotionOptions:
    """Options of ``run_i24motion``; the key ``dataset`` of the preset sets them (preset ``i24_motion``).

    Attributes:
        stitching: ``"none"`` keeps the provider's fragments; ``"experimental"`` links them with
            ``trajlab.experimental.i24_stitching`` (N2v3_K) before the run.
        table: ``"reference"``: the shipped table of the window's traffic state (INCEPTION v1.0, November 2022);
            ``"estimate"``: a table estimated on the window itself.
        estimate_minutes: With ``table="estimate"``, estimate on the first minutes of the window only; None: the whole
            window.
        chunk_minutes: Run the pipeline in time chunks of this length [min] (bounded memory); None: in one run.
        median_cut: Remove the positions beyond the median-side edge (``run_i24motion_preparation``).
        remove_duplicates: Remove the shorter fragment of each duplicate pair.
    """

    stitching: Literal["none", "experimental"] = "none"
    table: Literal["reference", "estimate"] = "reference"
    estimate_minutes: float | None = None
    chunk_minutes: float | None = 2.0
    median_cut: bool = True
    remove_duplicates: bool = False

    def __post_init__(self) -> None:
        """Check the choices.

        Raises:
            ValueError: If ``stitching`` or ``table`` is not one of its choices.
        """
        if self.stitching not in ("none", "experimental"):
            raise ValueError(f"stitching must be 'none' or 'experimental', got {self.stitching!r}")
        if self.table not in ("reference", "estimate"):
            raise ValueError(f"table must be 'reference' or 'estimate', got {self.table!r}")


@dataclass
class I24MotionResult:
    """Result of ``run_i24motion``.

    Attributes:
        tracks: Pipeline output (``TrackFrame``) of the main carriageway with ``edge_settling``, the positions off it
            appended without a lane (``off_mainline``), ``off_coverage`` and ``mm`` [mi]; with stitching also
            ``fragment_id``, ``is_bridge`` and ``stitch_joint``.
        events: Pipeline events.
        table: The lateral table used.
        counts: Counts of the preparation, with the window's traffic state and median speed [km/h].
        links: Link records of the stitching (empty without it).
        low_speed_links: ``detect_i24motion_low_speed_links`` of the stitched vehicles (empty without stitching).
    """

    tracks: pd.DataFrame
    events: pd.DataFrame
    table: pd.DataFrame
    counts: dict[str, object] = field(default_factory=dict)
    links: pd.DataFrame = field(default_factory=pd.DataFrame)
    low_speed_links: pd.DataFrame = field(default_factory=pd.DataFrame)


def run_i24motion(
    window: pd.DataFrame, config: PipelineConfig | str = "i24_motion", *, options: I24MotionOptions | None = None
) -> I24MotionResult:
    """Run one window of one direction of I-24 MOTION from the provider's fragments to lanes on the main carriageway.

    Args:
        window: Window of one direction (``read_i24motion_window`` output, or ``read_i24motion_corridor``), with
            ``in_window``.
        config: Pipeline configuration, or the name of a preset; with a name, its key ``dataset`` gives the options.
        options: Options; None: those of the preset (``config`` a name) or the defaults of ``I24MotionOptions``.

    Returns:
        The tracks and events of the window, the table, the counts and, with stitching, the links.

    Raises:
        ValueError: If the experimental stitching is asked for while the pipeline's own stitching step is on.
    """
    if isinstance(config, str):
        options = options or I24MotionOptions(**preset_dict(config).get("dataset", {}))
        config = load_preset(config)
    options = options or I24MotionOptions()
    if options.stitching == "experimental" and config.stitching.enabled:
        raise ValueError("the experimental stitching runs before the pipeline: set stitching.enabled = false")
    direction = window.attrs["direction"]
    # 1. the lateral table
    state: str  # a traffic state of the reference tables, or "estimated" for a table estimated on the window
    if options.table == "reference":
        state, median_kmh = estimate_i24motion_window_state(window)
        table = read_i24motion_reference_table(direction, state)
    else:
        state, median_kmh = "estimated", float("nan")
        table = _estimate_table(window, options.estimate_minutes)
    # 2. preparation
    prepared = run_i24motion_preparation(
        window, table, median_cut=options.median_cut, remove_duplicates=options.remove_duplicates
    )
    counts: dict[str, object] = {**prepared.counts, "window_state": state, "window_median_kmh": median_kmh}
    # 3. stitching (experimental) and the bridges at the joints
    links = low_speed = pd.DataFrame()
    if options.stitching == "experimental":
        from trajlab.experimental.i24_stitching import (
            compute_i24motion_bridges,
            detect_i24motion_low_speed_links,
            read_i24motion_stitch_params,
            stitch_i24motion,
        )

        params = read_i24motion_stitch_params(direction)
        stitched = stitch_i24motion(prepared.positions, params)
        links, low_speed = stitched.links, detect_i24motion_low_speed_links(stitched.positions)
        bridged = compute_i24motion_bridges(stitched.positions, trim_s=params.bridge_trim_s)
    else:  # every fragment is its own vehicle: the columns of the bridges, no joint
        unlinked = prepared.positions.assign(fragment_id=prepared.positions[C.ID], is_bridge=False)
        bridged = unlinked.sort_values([C.ID, C.TIME]).reset_index(drop=True)
        bridged["stitch_joint"] = False
    attrs = prepared.positions.attrs
    bridged.attrs = attrs
    del prepared
    gc.collect()
    # 4. the main carriageway through the pipeline
    off = detect_i24motion_off_mainline(bridged).to_numpy()
    mainline = bridged[~off]
    mainline.attrs = attrs
    result = _run_pipeline(mainline, config, options.chunk_minutes)
    # 5. settling labels, positions off the main carriageway, coverage
    tracks = _with_off_mainline(compute_i24motion_edge_labels(result.tracks), bridged[off])
    tracks["edge_settling"] = tracks["edge_settling"].astype("boolean").fillna(False).astype(bool)
    inside = mainline[mainline["in_window"]] if "in_window" in mainline else mainline
    coverage = detect_i24motion_off_coverage(inside, section_m=COVERAGE_SECTION_M)
    section = (tracks[C.POS_LON] // COVERAGE_SECTION_M).astype(int)
    by_section = coverage.set_index(coverage["lon_start"] // COVERAGE_SECTION_M)["off_coverage"]
    tracks["off_coverage"] = section.map(by_section).fillna(True).astype(bool)  # beyond the observed road: off
    tracks["mm"] = compute_i24motion_mm(tracks[C.POS_LON], direction)
    return I24MotionResult(
        tracks=tracks, events=result.events, table=table, counts=counts, links=links, low_speed_links=low_speed
    )


def _estimate_table(window: pd.DataFrame, minutes: float | None) -> pd.DataFrame:
    """Estimate the surface table on the window (first ``minutes``), without the fragments of the other carriageway."""
    kept = window[~detect_i24motion_other_carriageway(window).to_numpy()]
    sample = kept[kept["in_window"]]
    if minutes is not None:
        sample = sample[sample[C.TIME] < sample[C.TIME].min() + pd.Timedelta(minutes=minutes)]
    sample.attrs = window.attrs
    return estimate_i24motion_lateral_offsets(sample, model="surface")


def _run_pipeline(mainline: pd.DataFrame, config: PipelineConfig, chunk_minutes: float | None) -> PipelineResult:
    """Run the pipeline on the main carriageway, whole or in time chunks that overlap by ``HALO_S``.

    A track belongs to the chunk in which it starts. Each chunk runs on its own tracks, whole, together with every
    track that has a sample from ``HALO_S`` before the chunk to ``HALO_S`` after the end of its own tracks, so that
    the lane geometry, the HMM and the surroundings see the neighbours; only the chunk's own tracks are kept. The lane
    geometry is estimated per chunk, so a lane centre can differ slightly between chunks.
    """
    if chunk_minutes is None:
        frame = gpd.GeoDataFrame(mainline, geometry=gpd.points_from_xy(mainline[C.POS_LON], mainline[C.POS_LAT]))
        frame.attrs = mainline.attrs
        return run_pipeline_detailed(frame, None, config)
    chunk_s = 60.0 * chunk_minutes
    first = mainline.groupby(C.ID)[C.TIME].min()
    last = mainline.groupby(C.ID)[C.TIME].max()
    t0 = first.min()
    chunk = ((first - t0).dt.total_seconds() // chunk_s).astype(int)
    tracks, events = [], []
    for k in sorted(chunk.unique()):
        own = chunk.index[chunk == k]
        lo = t0 + pd.Timedelta(seconds=k * chunk_s - HALO_S)
        hi = last[own].max() + pd.Timedelta(seconds=HALO_S)
        context = first.index[(first <= hi) & (last >= lo)]
        part = mainline[mainline[C.ID].isin(context)]
        part = gpd.GeoDataFrame(part, geometry=gpd.points_from_xy(part[C.POS_LON], part[C.POS_LAT]))
        part.attrs = mainline.attrs
        result = run_pipeline_detailed(part, None, config)
        tracks.append(result.tracks[result.tracks[C.ID].isin(own)])
        events.append(result.events[result.events[C.ID].isin(own)] if len(result.events) else result.events)
        del part, result
        gc.collect()
    joined = pd.concat(tracks, ignore_index=True)
    joined.attrs = tracks[0].attrs
    return PipelineResult(tracks=joined, events=pd.concat(events, ignore_index=True))


def _with_off_mainline(tracks: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    """Append the positions off the main carriageway to the pipeline output, without a lane.

    They keep their corrected positions on the 0.1-s grid of the output; every lane column is -1 (unassigned) and
    ``off_mainline`` is True. The pipeline ran without them, so they have no speed, events or neighbours.
    """
    grid = off[C.TIME].dt.round(f"{int(round(1000 * C.OUTPUT_STEP_S))}ms")
    rows = off.assign(**{C.TIME: grid}).drop_duplicates([C.ID, C.TIME])
    columns = [c for c in (C.ID, C.TIME, C.POS_LON, C.POS_LAT, C.CLASS, C.LENGTH, C.WIDTH) if c in rows]
    lanes = {lane: C.UNASSIGNED_LANE for lane in (C.LANE, C.LANE_FIXED) if lane in tracks}
    rows = pd.DataFrame(rows[columns]).assign(**lanes, **{OFF_MAINLINE: True})
    main = pd.DataFrame(tracks).drop(columns=C.GEOMETRY, errors="ignore")  # positions are in pos_lon / pos_lat
    joined = pd.concat([main.assign(**{OFF_MAINLINE: False}), rows], ignore_index=True)
    joined = joined.sort_values([C.ID, C.TIME]).reset_index(drop=True)
    joined.attrs = tracks.attrs
    return joined
