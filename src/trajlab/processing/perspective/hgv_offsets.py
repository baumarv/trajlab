# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Correct the lateral perspective displacement of tall vehicles (page 02 of the pipeline steps 01-10).

``correct_perspective`` is the entry function of the step. ``PerspectiveParams.correction`` selects the method: one
empirical HGV offset per camera view (``view_offsets``, the method of the preset ``drone_hgv_paper``), one iterated
or constant offset per class group, the geometric model (``model``, ``correction``) or the joint estimation with the
lane geometry (``joint_offset``, experimental). The estimates come from diagnostic passes that label the lanes of
the uncorrected data (``label_lanes``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.processing.alignment import AlignmentParams, align_lateral_positions
from trajlab.processing.kinematics import KinematicsParams, reconstruct_kinematics
from trajlab.processing.lanes import LaneGeometryParams, estimate_lane_geometry
from trajlab.processing.lanes.assignment import LaneAssignmentParams, assign_lanes
from trajlab.processing.perspective.correction import apply_constant_class_offset, apply_lateral_perspective_correction
from trajlab.processing.perspective.model import fit_lateral_model, summarise_offsets
from trajlab.processing.perspective.view_offsets import estimate_view_offsets, offset_table
from trajlab.road_layout import AuxLaneZone, LaneCountZone, LaneLayout
from trajlab.typing import TrackFrame

logger = logging.getLogger(__name__)

#: Values of ``PerspectiveParams.correction`` ("none" switches the step off in the pipeline).
PERSPECTIVE_CORRECTIONS = (
    "none",
    "lateral_class_offset",
    "constant_class_offset",
    "class_offset_empirical",
    "joint_gmm",
    "class_offset_empirical_view",
)


@dataclass(frozen=True)
class PerspectiveParams:
    """Parameters of ``correct_perspective``; defaults of the preset ``drone_hgv_paper``.

    The fields and their meaning are those of the configuration section ``perspective``
    (``docs/configuration.md``); only the default of ``correction`` differs (the method of the preset instead of
    ``"none"``).

    Attributes:
        correction: Method: ``"class_offset_empirical_view"`` (one iterated empirical HGV offset per camera view),
            ``"class_offset_empirical"`` (one iterated offset per direction), ``"constant_class_offset"``,
            ``"lateral_class_offset"`` (geometric model) or ``"joint_gmm"`` (experimental). Defaults to
            ``"class_offset_empirical_view"``.
        kappa: ``lateral_class_offset``: class group -> kappa [-]; None estimates it. Defaults to None.
        d_c_m: ``lateral_class_offset``: lateral position [m] of the ground point of the camera. Defaults to None.
        offset_m: ``constant_class_offset`` / ``class_offset_empirical``: class group -> lateral shift [m]; None
            estimates it. Defaults to None.
        min_points: Minimum rows per class, lane and 50 m bin in a diagnostic pass. Defaults to 30.
        max_iter: Maximum diagnostic passes of the iterated estimates. Defaults to 4.
        tol_m: Stop when the absolute residual offset is below this [m]. Defaults to 0.05.
        max_offset_m: ``class_offset_empirical``: safety limit [m]. Defaults to 2.5.
        joint_offset_scope: ``joint_gmm``: ``"global"``, ``"lane"`` or ``"piecewise"``. Defaults to ``"global"``.
        joint_tau_m: ``joint_gmm``: prior SD of the offset [m]. Defaults to 1.5.
        joint_lane_tau_m: ``joint_gmm``: SD of the lane offsets around their mean [m]. Defaults to 0.5.
        joint_lane_min_sep_m: ``joint_gmm``: minimum distance [m] of displaced HGV centers of adjacent lanes.
            Defaults to 2.5.
        joint_section_m: ``joint_gmm``: section length [m]. Defaults to 300.0.
        joint_smooth_tau_m: ``joint_gmm``: SD of the change between neighboring sections [m]. Defaults to 0.3.
        joint_hgv_lane_alpha: ``joint_gmm``: strength of the Dirichlet prior favoring the right lanes. Defaults to 0.5.
        joint_hgv_exclude_left_lane: ``joint_gmm``: no HGVs in the leftmost of three or more lanes. Defaults to True.
        joint_mode_tie_nats: ``joint_gmm``: tolerance [nats per HGV point] of equivalent modes. Defaults to 0.05.
        joint_profile: ``joint_gmm``: evaluate the profile log posterior. Defaults to True.
        joint_profile_range_m: ``joint_gmm``: range of that profile [m]. Defaults to 3.0.
        joint_profile_step_m: ``joint_gmm``: grid step of that profile [m]. Defaults to 0.05.
        joint_max_outer: ``joint_gmm``: maximum outer iterations. Defaults to 20.
        joint_tol_m: ``joint_gmm``: stop when the offset changes by less than this [m]. Defaults to 0.01.
        joint_estimate: ``joint_gmm``: estimate of an earlier run; skips the estimation. Defaults to None.
        view_detection: ``"hgv_band"`` or ``"seams"``: how the view boundaries are found. Defaults to ``"hgv_band"``.
        view_boundaries_m: Fixed view boundaries along ``pos_lon`` [m]. Defaults to None.
        view_offsets_m: With ``view_boundaries_m``: fixed HGV offset per view [m]. Defaults to None.
        view_bin_m: Bin length of the HGV band profile [m]. Defaults to 50.0.
        view_min_segment_m: Minimum view length [m]. Defaults to 150.0.
        view_min_jump_m: Minimum offset step between views [m]. Defaults to 0.6.
        view_min_hgv: Minimum HGV samples per view. Defaults to 300.
        view_min_car: Minimum car samples per view. Defaults to 1000.
        view_blend_m: Offsets are blended over +- this around each boundary [m]. Defaults to 25.0.
        view_max_offset_m: Per-view safety limit [m]. Defaults to 5.0.
        view_ambiguous_pp: Readings closer than this [percentage points] are ambiguous. Defaults to 5.0.
        view_robust_reading: Robust reading of the per-view offset. Defaults to True.
        view_robust_margin_pp: Margin of the robust reading [percentage points]. Defaults to 10.0.
        view_max_abs_delta_m: Readings with ``|delta|`` above this [m] are not considered. Defaults to None.
    """

    correction: str = "class_offset_empirical_view"
    kappa: dict[str, float] | None = None
    d_c_m: float | None = None
    offset_m: dict[str, float] | None = None
    min_points: int = 30
    max_iter: int = 4
    tol_m: float = 0.05
    max_offset_m: float = 2.5
    joint_offset_scope: str = "global"
    joint_tau_m: float = 1.5
    joint_lane_tau_m: float = 0.5
    joint_lane_min_sep_m: float | None = 2.5
    joint_section_m: float = 300.0
    joint_smooth_tau_m: float = 0.3
    joint_hgv_lane_alpha: float = 0.5
    joint_hgv_exclude_left_lane: bool = True
    joint_mode_tie_nats: float = 0.05
    joint_profile: bool = True
    joint_profile_range_m: float = 3.0
    joint_profile_step_m: float = 0.05
    joint_max_outer: int = 20
    joint_tol_m: float = 0.01
    joint_estimate: dict[str, Any] | None = None  # Any: the stored estimate (numbers, lists and dicts)
    view_detection: str = "hgv_band"
    view_boundaries_m: Sequence[float] | None = None
    view_offsets_m: Sequence[float] | None = None
    view_bin_m: float = 50.0
    view_min_segment_m: float = 150.0
    view_min_jump_m: float = 0.6
    view_min_hgv: int = 300
    view_min_car: int = 1000
    view_blend_m: float = 25.0
    view_max_offset_m: float = 5.0
    view_ambiguous_pp: float = 5.0
    view_robust_reading: bool = True
    view_robust_margin_pp: float = 10.0
    view_max_abs_delta_m: float | None = None

    def __post_init__(self) -> None:
        """Check ``correction``.

        Raises:
            ValueError: If ``correction`` is not in ``PERSPECTIVE_CORRECTIONS``.
        """
        if self.correction not in PERSPECTIVE_CORRECTIONS:
            raise ValueError(f"correction must be one of {PERSPECTIVE_CORRECTIONS}, got {self.correction!r}")


#: Names of the fields of ``PerspectiveParams`` (the configuration section ``perspective`` has the same names).
PERSPECTIVE_FIELDS = tuple(f.name for f in fields(PerspectiveParams))


@dataclass(frozen=True, eq=False)
class PerspectiveResult:
    """Result of ``correct_perspective``.

    Attributes:
        tracks: The samples with the corrected ``pos_lat`` of tall vehicles.
        estimate: What was estimated or applied (the ``perspective`` record of the run metadata).
    """

    tracks: TrackFrame
    estimate: dict[str, Any]  # Any: offsets, boundaries, histories and diagnostics


def correct_perspective(
    tracks: TrackFrame,
    *,
    params: PerspectiveParams | None = None,
    layout: LaneLayout | None = None,
    lane_geometry: LaneGeometryParams | None = None,
    alignment: AlignmentParams | None = None,
    label_lanes: Callable[[TrackFrame], TrackFrame] | None = None,
) -> PerspectiveResult:
    """Correct the lateral displacement of tall vehicles (HGVs) that the camera perspective causes.

    Entry function of page 02 of the pipeline steps 01-10 (``docs/pipeline/02_perspective_correction.md``). Requires
    the columns ``pos_lon`` and ``pos_lat`` [m] (``project_to_reference_line``), ``class`` and, for the view method,
    ``id`` and ``datum``; corrects ``pos_lat`` [m] of the HGVs and adds no column. The offsets are estimated on
    diagnostic passes that label the lanes of the uncorrected data: by default the alignment, Savitzky-Golay
    kinematics, the lane geometry and the heuristic lane assignment with the parameters given here. Method: the
    HGV-minus-car offset per lane and bin, iterated per camera view (Baumann, Grau & Vortisch, ANT 2027).

    Example:
        >>> import trajlab
        >>> from trajlab.processing.perspective import PerspectiveParams, correct_perspective
        >>> from trajlab.processing.reference_line import project_to_reference_line
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = project_to_reference_line(raw[raw["orientation"] > 0], ref_east)
        >>> result = correct_perspective(tracks, params=PerspectiveParams(correction="class_offset_empirical"))
        >>> corrected, estimate = result.tracks, result.estimate

    Args:
        tracks: Projected samples of one direction of travel. Not modified.
        params: Parameters; None uses ``PerspectiveParams()``.
        layout: Number of main lanes and the zones of the site; None uses ``LaneLayout()`` (3 lanes, no zones).
        lane_geometry: Lane-geometry parameters (GMM priors; window and step of ``joint_gmm``); None uses
            ``LaneGeometryParams()``.
        alignment: Alignment parameters of the diagnostic pass and of ``joint_gmm``; None uses ``AlignmentParams()``.
        label_lanes: The diagnostic pass: a function that returns the samples with ``lane_fixed``; None uses
            ``diagnostic_lane_labels`` with the parameters above.

    Returns:
        The corrected samples and the estimate.
    """
    params = params or PerspectiveParams()
    layout = layout or LaneLayout()
    lane_geometry = lane_geometry or LaneGeometryParams()
    alignment = alignment or AlignmentParams()
    require_columns(tracks, (C.POS_LAT,), "correct_perspective")
    if label_lanes is None:
        label_lanes = diagnostic_lane_labels(layout, lane_geometry, alignment)
    # one method per call; each estimates on diagnostic passes and corrects pos_lat of the HGVs
    out, estimate = _dispatch(tracks, params, layout, lane_geometry, alignment, label_lanes)
    return PerspectiveResult(tracks=out, estimate=estimate)


def diagnostic_lane_labels(
    layout: LaneLayout, lane_geometry: LaneGeometryParams, alignment: AlignmentParams
) -> Callable[[TrackFrame], TrackFrame]:
    """Return the default diagnostic pass of ``correct_perspective``: lane labels of the uncorrected data.

    Args:
        layout: Number of main lanes and the zones of the site.
        lane_geometry: Lane-geometry parameters (also the ``direction_consistency_min`` of the pass).
        alignment: Alignment parameters.

    Returns:
        A function ``tracks -> tracks with lane_fixed`` that runs ``align_lateral_positions``,
        ``reconstruct_kinematics`` (Savitzky-Golay), ``estimate_lane_geometry`` and ``assign_lanes`` (heuristic).
    """
    consistency = lane_geometry.direction_consistency_min
    kinematics = KinematicsParams(method="savgol", direction_consistency_min=consistency)
    assignment = LaneAssignmentParams(method="heuristic", direction_consistency_min=consistency)

    def label_lanes(tracks: TrackFrame) -> TrackFrame:
        """Label the lanes of ``tracks`` (alignment, kinematics, lane geometry, heuristic assignment).

        Args:
            tracks: Projected samples.

        Returns:
            The samples with ``lane_fixed``.
        """
        width = lane_geometry.gmm_prior_eta_m
        out = align_lateral_positions(tracks, params=alignment, layout=layout, lane_width_m=width).tracks
        out = reconstruct_kinematics(out, params=kinematics).tracks
        out = estimate_lane_geometry(out, params=lane_geometry, layout=layout).tracks
        return assign_lanes(out, params=assignment, layout=layout).tracks

    return label_lanes


def _median_hgv_offset(df: TrackFrame, label_lanes: Callable[[TrackFrame], TrackFrame], min_points: int) -> float:
    """Return the median HGV-minus-car offset [m] of a diagnostic pass."""
    summary = summarise_offsets(offset_table(df, label_lanes, min_points))
    return float(summary.get("median_offset_m", np.nan))


@dataclass(frozen=True)
class _JointLanes:
    """The lane settings that ``estimate_joint_offset`` reads, from the layout and the lane-geometry parameters.

    Attributes:
        layout: Number of main lanes and the zones.
        geometry: Window and GMM priors.
    """

    layout: LaneLayout
    geometry: LaneGeometryParams

    @property
    def n_main_lanes(self) -> int:
        """Number of main lanes outside the lane-count zones."""
        return self.layout.n_main_lanes

    @property
    def auxiliary_lane_zones(self) -> Sequence[AuxLaneZone]:
        """Auxiliary-lane zones."""
        return self.layout.auxiliary_lane_zones

    @property
    def lane_count_zones(self) -> Sequence[LaneCountZone]:
        """Lane-count zones."""
        return self.layout.lane_count_zones

    @property
    def lon_step_m(self) -> float:
        """Window step [m]."""
        return self.geometry.lon_step_m

    @property
    def window_size_m(self) -> float:
        """Window length [m]."""
        return self.geometry.window_size_m

    @property
    def gmm_prior_eta_m(self) -> float:
        """Prior lane width [m]."""
        return self.geometry.gmm_prior_eta_m

    @property
    def gmm_prior_kappa(self) -> float:
        """Prior strength of the lane width."""
        return self.geometry.gmm_prior_kappa

    @property
    def gmm_prior_nu(self) -> float:
        """Prior degrees of freedom of the lane variance."""
        return self.geometry.gmm_prior_nu

    @property
    def gmm_prior_varsigma2_m2(self) -> float:
        """Prior lane variance [m^2]."""
        return self.geometry.gmm_prior_varsigma2_m2

    def max_main_lanes(self) -> int:
        """Return the largest number of main lanes anywhere on the section.

        Returns:
            The largest number of main lanes of the layout.
        """
        return self.layout.max_main_lanes()


def _dispatch(
    df: TrackFrame,
    p: PerspectiveParams,
    layout: LaneLayout,
    lane_geometry: LaneGeometryParams,
    alignment: AlignmentParams,
    label_lanes: Callable[[TrackFrame], TrackFrame],
) -> tuple[TrackFrame, dict[str, Any]]:  # Any: the estimate
    """Correct the lateral perspective displacement of tall vehicles (optional step after the projection).

    ``perspective.correction`` selects the method: ``class_offset_empirical_view``, ``joint_gmm``,
    ``class_offset_empirical``, ``constant_class_offset`` or the lateral model (``kappa``, ``d_c_m``; estimated by a
    diagnostic pass if not configured). Returns the corrected samples and the estimate.
    """
    offset: Any  # Any: class-group offsets (dict), possibly None from the configuration
    history: list[float]
    if p.correction == "class_offset_empirical_view":
        return estimate_view_offsets(df, p, layout, lane_geometry.priors(), label_lanes)
    if p.correction == "joint_gmm":
        from trajlab.processing.perspective.joint_offset import estimate_joint_offset

        res = estimate_joint_offset(df, p, _JointLanes(layout, lane_geometry), alignment)
        df = df.copy()
        df[C.POS_LAT] = df[C.POS_LAT].to_numpy(dtype=float) - res.pop("shift")
        return df, res
    if p.correction == "class_offset_empirical":
        if p.offset_m is not None:
            offset, history = dict(p.offset_m), []
        else:
            shift, history = 0.0, []
            for _ in range(max(1, p.max_iter)):
                shifted = apply_constant_class_offset(df, {"hgv": shift})
                residual = _median_hgv_offset(shifted, label_lanes, p.min_points)
                history.append(residual)
                if not np.isfinite(residual):
                    break
                shift += residual
                if abs(residual) < p.tol_m:
                    break
            offset = {"hgv": shift} if history and np.isfinite(history[0]) else {}
            converged = bool(history) and np.isfinite(history[-1]) and abs(history[-1]) < max(p.tol_m, 0.2)
            if offset and (abs(shift) > p.max_offset_m or not converged):
                logger.warning(
                    f"HGV offset not applied: estimate {shift:+.2f} m, residuals {np.round(history, 2).tolist()} "
                    f"(limit {p.max_offset_m} m)"
                )
                offset = {}
        df = apply_constant_class_offset(df, offset)
        return df, {
            "applied": bool(offset),
            "offset_m": offset,
            "source": "config" if p.offset_m is not None else "estimated",
            "residuals_m": history,
        }
    if p.correction == "constant_class_offset":
        offset, source = p.offset_m, "config"
        if offset is None:
            med = _median_hgv_offset(df, label_lanes, p.min_points)
            offset, source = ({"hgv": float(med)} if np.isfinite(med) else {}), "estimated"
        df = apply_constant_class_offset(df, offset)
        return df, {"applied": bool(offset), "offset_m": offset, "source": source}
    kappa, d_c, source = p.kappa, p.d_c_m, "config"
    if kappa is None or d_c is None:
        fit = fit_lateral_model(offset_table(df, label_lanes, p.min_points))
        source = "estimated"
        if not np.isfinite(fit.get("kappa", np.nan)):
            logger.warning(f"Perspective correction skipped: model not identifiable ({fit.get('n_lanes', 0)} lanes)")
            return df, {"applied": False, "fit": fit}
        kappa, d_c = {"hgv": fit["kappa"]}, fit["d_c_m"]
    df = apply_lateral_perspective_correction(df, kappa, d_c)
    return df, {"applied": True, "kappa": kappa, "d_c_m": d_c, "source": source}


__all__ = [
    "PERSPECTIVE_CORRECTIONS",
    "PERSPECTIVE_FIELDS",
    "PerspectiveParams",
    "PerspectiveResult",
    "correct_perspective",
    "diagnostic_lane_labels",
]
