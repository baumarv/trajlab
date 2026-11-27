# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``perspective``: lateral perspective correction of tall vehicles (after Step 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Allowed values of ``PerspectiveConfig.correction``.
PERSPECTIVE_CORRECTIONS = (
    "none",
    "lateral_class_offset",
    "constant_class_offset",
    "class_offset_empirical",
    "joint_gmm",
    "class_offset_empirical_view",
)
#: Allowed values of ``PerspectiveConfig.view_detection``.
VIEW_DETECTIONS = ("hgv_band", "seams")
#: Allowed values of ``PerspectiveConfig.joint_offset_scope``.
JOINT_OFFSET_SCOPES = ("global", "lane", "piecewise")


@dataclass
class PerspectiveConfig:
    """Optional step after projection: lateral perspective correction of tall vehicles (``docs/pipeline/02``).

    The box center of a tall vehicle is displaced laterally by ``kappa *
    (pos_lat - d_c)`` relative to a car (geometric model);
    the step subtracts this from ``pos_lat`` of the vehicles of the class
    groups in ``kappa``.

    Attributes:
        correction: ``"none"`` (default), ``"lateral_class_offset"`` (geometric model) or ``"constant_class_offset"``
            (one median lateral shift per class group, the simpler alternative of the ablation) or
            ``"class_offset_empirical"`` (the constant shift, re-estimated on the corrected data until the residual
            HGV-minus-car offset is below ``tol_m``; the first estimate is biased towards zero because shifted HGVs are
            partly assigned to the neighboring lane) or ``"class_offset_empirical_view"`` (one iterated empirical
            offset per camera view, the method of the ANT 2027 paper; views from the HGV band profile or
            ``view_boundaries_m``) or ``"joint_gmm"`` (experimental: joint estimation with the lane geometry; not
            recommended, it did worse than the empirical offsets on the evaluation data).
        kappa: Class group -> kappa [-], e.g. ``{"hgv": -0.095}``. ``None``: estimated by a first diagnostic pass
            of the pipeline (needs at least two lanes with HGVs). Defaults to None.
        d_c_m: Lateral position [m] of the camera's ground point in this direction's projected ``pos_lat`` frame.
            Defaults to None.
        offset_m: ``constant_class_offset``: class group -> lateral shift [m] subtracted from ``pos_lat``; ``None``:
            median class-minus-car offset from a first diagnostic pass. Defaults to None.
        min_points: Minimum rows per class, lane and 50 m bin in the diagnostic pass. Defaults to 30.
        max_iter: ``class_offset_empirical``: maximum diagnostic passes. Defaults to 4.
        tol_m: ``class_offset_empirical``: stop when the absolute residual offset is below this [m]. Defaults to 0.05.
        max_offset_m: ``class_offset_empirical``: safety limit; an estimate above this [m] or one that has not converged
            after ``max_iter`` passes is not applied (warning). The estimate needs cars and HGVs in the same lane;
            without them it can diverge. Defaults to 2.5.
        joint_offset_scope: ``joint_gmm`` (experimental): the HGV offset is a parameter of the
            restricted lane mixture, estimated jointly with the lane geometry on a car-only aligned frame; ``"global"``
            (one offset per direction), ``"lane"`` (one per lane, hierarchical prior) or ``"piecewise"`` (one per
            section, smoothness prior). Defaults to ``"global"``.
        joint_tau_m: ``joint_gmm``: prior SD of the offset [m], ``delta ~ N(0, tau^2)`` (weak; about the largest offsets
            seen on the recordings of the ANT 2027 paper). Defaults to 1.5.
        joint_lane_tau_m: ``joint_gmm`` / ``"lane"``: SD of the lane offsets around their common mean [m].
            Defaults to 0.5.
        joint_lane_min_sep_m: ``joint_gmm`` / ``"lane"``: minimum distance [m] of the displaced HGV centers of adjacent
            lanes (about an HGV width), i.e. ``delta_j - delta_{j+1} <= dmu - min_sep``. Without it, converging lane
            offsets can describe one HGV lane as two (non-identifiable); None disables. Defaults to 2.5.
        joint_section_m: ``joint_gmm`` / ``"piecewise"``: section length [m]. Defaults to 300.
        joint_smooth_tau_m: ``joint_gmm`` / ``"piecewise"``: SD of the change between neighboring sections [m].
            Defaults to 0.3.
        joint_hgv_lane_alpha: ``joint_gmm``: strength of a weak Dirichlet prior on the HGV lane weights favoring the
            right lanes (alpha from 1 + strength for lane 1 to 1 for the leftmost lane; 0 = uniform). Breaks the
            ``delta`` / ``delta - dmu`` ambiguity. Defaults to 0.5.
        joint_hgv_exclude_left_lane: ``joint_gmm``: no HGVs in the leftmost lane where there are three or more lanes
            (StVO section 7(3c)); removes the ambiguity "lane j with delta_j" vs "lane j+1 with delta_j - dmu" for the
            middle lane. Defaults to True.
        joint_mode_tie_nats: ``joint_gmm``: candidate offsets (local maxima of the profile, refined) whose log posterior
            is within this many nats per HGV point of the best count as equivalent; among them the one with the largest
            HGV share in the right lane is used. Defaults to 0.05.
        joint_profile: ``joint_gmm``: evaluate the profile log posterior of the global offset (identifiability
            diagnosis, stored in the run metadata); its local maxima are the candidate start values. Without it the
            candidates start from -2, -1, 0, 1 and 2 m. Defaults to True.
        joint_profile_range_m: ``joint_gmm``: the profile log posterior of the global offset is evaluated on ``[-range,
            range]`` [m]. Defaults to 3.0.
        joint_profile_step_m: grid step of that profile [m]. Defaults to 0.05.
        joint_max_outer: ``joint_gmm``: maximum outer iterations of the offset update. Defaults to 20.
        joint_tol_m: ``joint_gmm``: stop when the offset changes by less than this [m]. Defaults to 0.01.
        joint_estimate: ``joint_gmm``: estimate of an earlier run (``delta_global``, ``delta_lane`` or ``delta_section``
            as in the run metadata); skips the estimation, e.g. to reuse it for a second Step 5 method. With scope
            ``"lane"`` or ``"piecewise"`` and only ``delta_global`` given, the global stage is taken from it and only
            the lane / section offsets are estimated. Defaults to None (estimate).
        view_detection: ``class_offset_empirical_view``: how the camera-view boundaries along ``s`` are found:
            ``"hgv_band"`` (steps of the label-free HGV band relative to the car lane centers) or ``"seams"`` (tracking
            evidence: track starts/ends and lateral jumps). Defaults to ``"hgv_band"``.
        view_boundaries_m: fixed view boundaries along ``s`` [m] instead of the detection. Defaults to None.
        view_offsets_m: with ``view_boundaries_m``: fixed HGV offset per view [m] (estimate of an earlier run, e.g. for
            a second Step 5 method); skips the estimation. Defaults to None.
        view_bin_m: bin length of the HGV band profile [m]. Defaults to 50.
        view_min_segment_m: minimum view length [m]. Defaults to 150.
        view_min_jump_m: minimum offset step between views [m]. Defaults to 0.6.
        view_min_hgv: minimum HGV samples per view; fewer: the direction-wide estimate is used there. Defaults to 300.
        view_min_car: minimum car samples per view. Defaults to 1000.
        view_blend_m: the offsets are blended linearly over +-``view_blend_m`` around each boundary [m]. Defaults to 25.
        view_max_offset_m: per-view safety limit [m] (larger: the direction-wide estimate). Defaults to 5.0.
        view_ambiguous_pp: readings ``delta`` / ``delta +- dmu`` closer than this (percentage points of HGV samples
            within 0.5 m of a car lane center) are decided by the keep-right share and flagged ambiguous. Defaults to 5.
        view_robust_reading: robust reading of the per-view offset: the lane-1 share ignores samples in the
            auxiliary-lane zones, and the keep-right check is skipped when the center criterion separates the best
            reading from the next by at least ``view_robust_margin_pp``. Defaults to True since 1.0 (False: the earlier
            reading rule without these two changes).
        view_robust_margin_pp: see ``view_robust_reading`` [percentage points]. Defaults to 10.
        view_max_abs_delta_m: readings with ``|delta|`` above this [m] are not considered (e.g. 2 m for top-down drones;
            keep None for oblique set-ups). Only with ``view_robust_reading``. Defaults to None.
    """

    correction: str = "none"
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
    joint_estimate: dict[str, Any] | None = None
    view_detection: str = "hgv_band"
    view_boundaries_m: list[float] | None = None
    view_offsets_m: list[float] | None = None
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
        """Check the string options against their allowed values.

        Raises:
            ValueError: If ``joint_offset_scope``, ``view_detection`` or ``correction`` is not an allowed value.
        """
        if self.joint_offset_scope not in JOINT_OFFSET_SCOPES:
            raise ValueError(f"perspective.joint_offset_scope must be one of {JOINT_OFFSET_SCOPES}")
        if self.view_detection not in VIEW_DETECTIONS:
            raise ValueError(f"perspective.view_detection must be one of {VIEW_DETECTIONS}")
        if self.correction not in PERSPECTIVE_CORRECTIONS:
            raise ValueError(
                f"perspective.correction must be one of {PERSPECTIVE_CORRECTIONS}, got {self.correction!r}"
            )

    @property
    def enabled(self) -> bool:
        """Whether a correction is configured (``correction != "none"``)."""
        return self.correction != "none"
