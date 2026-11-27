# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Align the lateral axis of the projected trajectories to the lower road edge (page 03 of the pipeline steps 01-10).

``align_to_lower_bound`` removes the curvature of the lane bands so that the lanes become horizontal bands with the
rightmost main lane (lane 1) near ``pos_lat = target_offset_m``; ``align_lateral_positions`` is the entry function
of the step, with its parameters in ``AlignmentParams``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.road_layout import LaneLayout
from trajlab.typing import TrackFrame

if TYPE_CHECKING:
    from trajlab.road_layout import AuxLaneZone, LaneCountZone

logger = logging.getLogger(__name__)

#: Numerical guard [m] against a zero taper length.
EPS = 1e-9


def align_to_lower_bound(
    df_direction: TrackFrame,
    km_step: float = 10.0,
    smoothing_sigma_m: float = 30.0,
    lon_col: str = C.POS_LON,
    lat_col: str = C.POS_LAT,
    quantile: float = 0.05,
    target_offset_m: float = 2.0,
    edge_freeze_bins: int = 10,
    aux_lane_zones: Sequence[AuxLaneZone] | None = None,
    edge_freeze_m: float | None = None,
    lane_count_zones: Sequence[LaneCountZone] | None = None,
    n_main_lanes: int = 3,
    lane_width_m: float = 3.75,
    profile_classes: Sequence[str] | None = None,
) -> tuple[TrackFrame, pd.DataFrame]:
    """Align the lateral coordinates horizontally to the lower road edge.

    Corrects for centerline curvature by computing the 5th-percentile
    (right-most) lateral offset profile along the longitudinal axis, smoothing
    it with a Gaussian filter, and subtracting this profile from all lateral
    coordinates. The result is shifted so that the right-most edge sits at
    ``y = +2.0 m``, which corresponds to the geometric center of the rightmost
    lane.

    This step converts curved, non-horizontal lane bands into parallel,
    horizontal bands that are independent of road curvature—making downstream
    GMM lane detection much more reliable.

    A boundary freeze is applied to the first and last ``edge_freeze_m``
    metres (or ``edge_freeze_bins`` bins) to avoid edge artifacts from sparse
    data near the field-of-view boundaries. The freeze also hides real
    lateral changes of the road edge there, e.g. an exit taper.

    Inside auxiliary-lane zones the lowest lateral band is the auxiliary
    lane, not the right edge of the main carriageway. Bins that overlap a
    zone are therefore left out of the lower-bound profile, which is
    interpolated linearly across them (over ``pos_lon``) before smoothing.
    Without zones the result is unchanged.

    Lane-count zones on the right side (``side == "right"``) move the road edge by whole lanes; there the profile
    is referred back to the cross-section of ``n_main_lanes`` lanes (with a linear taper of ``taper_m``), so that
    lane positions and numbers stay continuous.

    Args:
        df_direction: Samples of a single direction of travel with ``pos_lon`` and ``pos_lat`` [m].
        km_step: Bin width along the longitudinal axis [m] (resolution of the correction profile).
        smoothing_sigma_m: Standard deviation of the Gaussian smoothing of the profile [m].
        lon_col: Column of the longitudinal position [m].
        lat_col: Column of the lateral position [m].
        quantile: Quantile (0-1) of ``lat_col`` per bin that defines the lower bound.
        target_offset_m: Lateral position [m] that the lower bound is moved to (the centre of the rightmost lane).
        edge_freeze_bins: Number of bins at each end whose profile value is frozen to that of the first interior
            bin. Applied only when the profile has more than ``2 * edge_freeze_bins`` bins; 0 disables it.
        aux_lane_zones: ``AuxLaneZone`` intervals (``pos_lon`` [m], widened by one bin) to leave out of the
            profile; None for none.
        edge_freeze_m: Length [m] at each end to freeze; overrides ``edge_freeze_bins`` (converted with
            ``round(edge_freeze_m / km_step)``). None uses ``edge_freeze_bins``.
        lane_count_zones: ``LaneCountZone`` intervals (lane gain or drop); only zones on the right side change the
            profile. None for none.
        n_main_lanes: Number of main lanes outside the lane-count zones.
        lane_width_m: Lane width [m] used to refer the edge back in lane-count zones.
        profile_classes: Classes whose samples define the profile (e.g. cars, whose positions are not displaced
            by perspective); the profile is applied to all rows. None (or no ``class`` column) uses all samples.

    Returns:
        ``(df_aligned, lower_bound_profile)``: a copy of the input with corrected ``lat_col``, the original values
        in ``<lat_col>_raw`` and the subtracted profile in ``y_correction`` [m]; and the profile with the columns
        ``x_bin`` (bin start [m]), ``lat_col`` (lower bound per bin after zones, gap filling and edge freeze [m])
        and ``y_smooth`` (smoothed profile [m]).
    """
    logger.info("Starting alignment to lower bound...")
    df = df_direction.copy()

    # 1. Define fine bins along the longitudinal axis
    df["x_bin"] = (df[lon_col] // km_step) * km_step

    # 2. Find the LOWER BOUND (a low quantile ignores extreme outliers)
    # The profile may be taken from some classes only (e.g. cars, whose positions are not displaced by
    # perspective); it is applied to all rows. Bins without such rows are interpolated below.
    src = df if not profile_classes or C.CLASS not in df.columns else df[df[C.CLASS].isin(profile_classes)]
    lower_bound: Any = src.groupby("x_bin")[lat_col].quantile(quantile).reindex(sorted(df["x_bin"].unique()))
    lower_bound = lower_bound.rename_axis("x_bin").reset_index()
    lower_bound = lower_bound.sort_values("x_bin")

    # 2b. Inside auxiliary-lane zones the lowest band is the auxiliary lane,
    # not the road edge: bridge those bins by interpolating over pos_lon. The
    # zone is widened by one bin on each side: with longitudinal noise a few
    # auxiliary-lane points fall into the bin just outside the zone, whose low
    # quantile would otherwise become the interpolation anchor and tilt the
    # whole zone (seen on the synthetic merge examples at 10 Hz).
    if aux_lane_zones:
        x_bins = lower_bound["x_bin"].to_numpy()
        in_zone = np.zeros(len(x_bins), dtype=bool)
        zone: Any  # Any: AuxLaneZone here, LaneCountZone in 2c
        for zone in aux_lane_zones:
            in_zone |= (x_bins < zone.lon_end + km_step) & (x_bins + km_step > zone.lon_start - km_step)
        if in_zone.all():
            logger.warning("All alignment bins lie in auxiliary-lane zones; the zones are ignored for alignment.")
        elif in_zone.any():
            keep = ~in_zone
            lower_bound.loc[in_zone, lat_col] = np.interp(
                x_bins[in_zone], x_bins[keep], lower_bound.loc[keep, lat_col].to_numpy()
            )

    # 2c. Lane-count zones on the right side move the road edge by whole lanes: refer the edge back to the
    # cross-section of n_main_lanes so that lane positions and numbers stay continuous (lane gain/drop).
    for zone in lane_count_zones or []:
        if getattr(zone, "side", "left") == "right":
            x = lower_bound["x_bin"].to_numpy() + km_step / 2
            taper = max(float(getattr(zone, "taper_m", 0.0)), EPS)
            weight = np.clip(np.minimum(x - (zone.lon_start - taper), (zone.lon_end + taper) - x) / taper, 0.0, 1.0)
            lower_bound[lat_col] = lower_bound[lat_col] - weight * (n_main_lanes - zone.n_lanes) * lane_width_m

    # Fill gaps by linear interpolation
    lower_bound[lat_col] = lower_bound[lat_col].interpolate(method="linear")

    # 3. Stable edge freeze (fixes hooks at field of view boundaries)
    n_freeze = int(round(edge_freeze_m / km_step)) if edge_freeze_m is not None else edge_freeze_bins
    if n_freeze > 0 and len(lower_bound) > 2 * n_freeze:
        lat_loc = lower_bound.columns.get_loc(lat_col)
        lower_bound.iloc[:n_freeze, lat_loc] = lower_bound.iloc[n_freeze][lat_col]
        lower_bound.iloc[-n_freeze:, lat_loc] = lower_bound.iloc[-(n_freeze + 1)][lat_col]

    # 4. Smooth profile using 1D Gaussian filter
    sigma_bins = smoothing_sigma_m / km_step
    lower_bound["y_smooth"] = gaussian_filter1d(lower_bound[lat_col].values, sigma=sigma_bins, mode="nearest")

    # 5. Subtract baseline and move it to target_offset_m (centre of lane 1)
    y_correction = np.interp(df[lon_col], lower_bound["x_bin"], lower_bound["y_smooth"])
    df[f"{lat_col}_raw"] = df[lat_col]
    df[lat_col] = df[lat_col] - y_correction + target_offset_m
    df[C.Y_CORRECTION] = y_correction

    df.drop(columns=["x_bin"], inplace=True)
    logger.info("Alignment completed!")
    return df, lower_bound


@dataclass(frozen=True)
class AlignmentParams:
    """Parameters of the road-edge alignment (``align_lateral_positions``); defaults of the preset ``drone_hgv_paper``.

    Attributes:
        km_step: Longitudinal bin width of the road-edge profile [m]. Defaults to 10.0.
        smoothing_sigma_m: Gaussian smoothing sigma of the profile [m]. Defaults to 30.0.
        quantile: Quantile (0-1) of ``pos_lat`` per bin that defines the right road edge. Defaults to 0.05.
        target_offset_m: Lateral position [m] the road-edge profile is moved to (center of lane 1). Defaults to 2.0.
        edge_freeze_m: Length [m] at each end of the profile frozen to the first interior value; 0 disables the
            freeze. Defaults to 0.0.
        edge_freeze_bins: Legacy setting in bins; overrides ``edge_freeze_m`` if set. Defaults to None.
        profile_classes: Classes whose positions define the road-edge profile; None uses all rows. Defaults to None.
    """

    km_step: float = 10.0
    smoothing_sigma_m: float = 30.0
    quantile: float = 0.05
    target_offset_m: float = 2.0
    edge_freeze_m: float = 0.0
    edge_freeze_bins: int | None = None
    profile_classes: Sequence[str] | None = None


@dataclass(frozen=True, eq=False)
class AlignmentResult:
    """Result of ``align_lateral_positions``.

    Attributes:
        tracks: The aligned samples.
        edge_profile: The lower-bound profile per bin (the second result of ``align_to_lower_bound``).
    """

    tracks: TrackFrame
    edge_profile: pd.DataFrame


def align_lateral_positions(
    tracks: TrackFrame,
    *,
    params: AlignmentParams | None = None,
    layout: LaneLayout | None = None,
    lane_width_m: float = 3.75,
) -> AlignmentResult:
    """Align the lateral positions to the lower road edge, so that the lanes become horizontal bands.

    Entry function of page 03 of the pipeline steps 01-10 (``docs/pipeline/03_alignment.md``). Requires the columns
    ``pos_lon`` and ``pos_lat`` [m] (``project_to_reference_line``); changes ``pos_lat`` and adds ``pos_lat_raw``
    [m] (before the alignment) and ``y_correction`` [m]. Method: the lower-quantile profile of ``pos_lat`` along the
    road, smoothed and subtracted (``align_to_lower_bound``).

    Example:
        >>> import trajlab
        >>> from trajlab.processing.alignment import align_lateral_positions
        >>> from trajlab.processing.reference_line import project_to_reference_line
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = project_to_reference_line(raw[raw["orientation"] > 0], ref_east)
        >>> aligned = align_lateral_positions(tracks).tracks

    Args:
        tracks: Samples of one direction of travel. Not modified.
        params: Alignment parameters; None uses ``AlignmentParams()``.
        layout: Number of main lanes and the zones of the site; None uses ``LaneLayout()`` (3 lanes, no zones).
        lane_width_m: Lane width [m] used for lane-count zones on the right side. Defaults to 3.75 (the prior
            ``lanes.gmm_prior_eta_m`` of the preset).

    Returns:
        The aligned samples and the road-edge profile.
    """
    params = params or AlignmentParams()
    layout = layout or LaneLayout()
    require_columns(tracks, (C.POS_LON, C.POS_LAT), "align_lateral_positions")
    # the legacy edge_freeze_bins wins over edge_freeze_m
    edge_freeze_m = params.edge_freeze_m if params.edge_freeze_bins is None else None
    aligned, profile = align_to_lower_bound(
        tracks,
        km_step=params.km_step,
        smoothing_sigma_m=params.smoothing_sigma_m,
        quantile=params.quantile,
        target_offset_m=params.target_offset_m,
        edge_freeze_bins=params.edge_freeze_bins,  # type: ignore[arg-type]  # None only with edge_freeze_m
        edge_freeze_m=edge_freeze_m,
        aux_lane_zones=layout.auxiliary_lane_zones,
        lane_count_zones=layout.lane_count_zones,
        n_main_lanes=layout.n_main_lanes,
        lane_width_m=lane_width_m,
        profile_classes=params.profile_classes,
    )
    return AlignmentResult(tracks=aligned, edge_profile=profile)
