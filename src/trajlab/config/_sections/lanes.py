# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``lanes``: Step 4, the lane tracking, with the HMM parameters and the site zones.

The zones (auxiliary lanes, lane-count changes) are entered per site in ``pos_lon`` [m] along the direction
of travel; lane 0 = auxiliary or ramp lane, 1 = rightmost main lane.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# defined without the configuration, for the processing steps; re-exported here
from trajlab.road_layout import AUX_LANE_ZONE_KINDS, AuxLaneZone, LaneCountZone, lanes_at  # noqa: F401

#: Allowed values of ``LanesConfig.assignment_method``.
LANE_ASSIGNMENT_METHODS = ("heuristic", "hmm")
#: Allowed values of ``LanesConfig.gmm_model``.
GMM_MODELS = ("free", "restricted")


@dataclass
class HmmConfig:
    """Hidden-Markov-model lane assignment (``lanes.assignment_method = "hmm"``).

    Rates are per second and converted per sample with ``p = 1 - exp(-rate
    * dt)``, so results do not depend on the sampling rate.

    Attributes:
        rate_in_event: Rate (1/s) of a switch towards the detected side inside a detector interval. Defaults to 2.0.
        rate_background: Rate (1/s) of any other switch. Defaults to 1e-3.
        sigma_floor_m: Minimum lateral spread of a lane (m). Defaults to 0.4 (0.2 in the original specification).
        epsilon: Weight of the outlier floor in the emission. Defaults to 1e-3.
        emission_floor: ``"relative"`` (floor relative to the best lane, default) or ``"uniform"`` (uniform over the
            lateral range, as originally specified); see ``processing.lanes.hmm.emission_logprob``.
        initial_geometry: Where the lane centers of the first decoding come from: ``"labels"`` (default; medians of the
            Step 4 labels per ``em_bin_m`` bin outside detector intervals, smoothed with ``em_smooth_sigma_m``) or
            ``"tracker"`` (the rolling GMM tracker centers of Step 4, interpolated along s).
        zone_margin_m: Lane 0 is valid up to this distance (m) beyond the ends of an auxiliary-lane zone. Defaults to
            10.0.
        merge_gap_s: Detector intervals of one vehicle less than this far apart (s) form one manoeuvre for the A -> B ->
            A collapse (excursion split into "out" and "back"). Defaults to 1.0.
        max_dwell_s: A->B->A inside one joined manoeuvre window is collapsed to A only if the time in B is at most this
            (s; a longer stay in B counts as two real lane changes). Defaults to 2.0.
        aux_lane_fallback: If zones are configured but Step 4 gave lane 0 no points, lane 0 still exists with center
            ``c_1`` minus a lane width (e.g. a short deceleration lane at the end of the section). Defaults to True.
        conflict_margin_m: Feasibility: two vehicles in one lane conflict if their centers are closer than (L1 + L2)
            / 2 plus this margin (m). Defaults to 1.0.
        conflict_penalty: Log-penalty added to the emission of the less confident vehicle for the occupied lane on
            conflict frames. Defaults to log(1e-4).
        max_conflict_iterations: Re-decoding rounds. Defaults to 10.
        duplicate_min_overlap_sec: Conflicts longer than this (s) between two confident vehicles less than
            ``duplicate_max_lateral_m`` apart are flagged as suspected duplicate tracks instead of re-assigned. Defaults
            to 1.0.
        duplicate_min_confidence: Duplicate flag: the lane confidence (0-1) of both vehicles must exceed this (see
            ``duplicate_min_overlap_sec``). Defaults to 0.9.
        duplicate_max_lateral_m: Duplicate flag: the vehicles must be laterally closer than this [m] (see
            ``duplicate_min_overlap_sec``). Defaults to 0.5.
        max_em_iterations: Alternating estimation of lane centers and labels. Defaults to 3.
        em_tolerance: Stop when less than this share of labels changes. Defaults to 0.001 (0.1 %).
        em_bin_m: Bin length of the center re-estimation (m). Defaults to 10.0.
        em_smooth_sigma_m: Gaussian smoothing of the center profile (m). Defaults to 30.0.
        min_points_per_bin: Minimum points of a lane in a bin (about one vehicle per 10 m bin at 30 Hz). Defaults to 10.
        conflict_damping: Damped conflict resolution: only conflict episodes of a pair lasting
            at least ``conflict_min_duration_sec`` are resolved, the penalty window of the re-assigned vehicle covers at
            least ``conflict_hold_sec`` (not into its detected lane changes), and every conflict episode of a pair is
            resolved at most once. Defaults to True since 1.0 (False: every conflict frame is resolved, the behavior
            before 1.0).
        conflict_min_duration_sec: ``t_min`` of the damping (s). Defaults to 1.0.
        conflict_hold_sec: ``t_hold`` of the damping (s). Defaults to 2.0.
        min_aux_zone_m: The HMM ignores auxiliary-lane zones shorter than this (m): their lane center cannot be
            estimated from the 50 m bins, the auxiliary state then pulls lane-1 vehicles in and must release them at the
            zone edges. The zones stay in the site configuration (alignment, heuristic).
            Defaults to 50.0 since 1.0, the bin length of the auxiliary-lane center estimate (0.0: off).
    """

    rate_in_event: float = 2.0
    rate_background: float = 1e-3
    sigma_floor_m: float = 0.4
    epsilon: float = 1e-3
    emission_floor: str = "relative"
    initial_geometry: str = "labels"
    zone_margin_m: float = 10.0
    merge_gap_s: float = 1.0
    max_dwell_s: float = 2.0
    aux_lane_fallback: bool = True
    conflict_margin_m: float = 1.0
    conflict_penalty: float = float(np.log(1e-4))
    max_conflict_iterations: int = 10
    duplicate_min_overlap_sec: float = 1.0
    duplicate_min_confidence: float = 0.9
    duplicate_max_lateral_m: float = 0.5
    max_em_iterations: int = 3
    em_tolerance: float = 0.001
    em_bin_m: float = 10.0
    em_smooth_sigma_m: float = 30.0
    min_points_per_bin: int = 10
    conflict_damping: bool = True
    conflict_min_duration_sec: float = 1.0
    conflict_hold_sec: float = 2.0
    min_aux_zone_m: float = 50.0


@dataclass
class LanesConfig:
    """Step 4: GMM lane tracking.

    Attributes:
        enabled: Run the step. Defaults to True.
        n_main_lanes: Lanes of the main carriageway (without auxiliary lanes); upper bound for the GMM component count.
            Defaults to 3.
        auxiliary_lane_zones: Sections with an auxiliary lane (lane 0), in ``pos_lon`` meters. Also used by the
            alignment. Defaults to no zones.
        lon_step_m: Step between rolling GMM window centers in meters. Defaults to 50.0 m.
        window_size_m: Longitudinal width of each GMM window in meters. Defaults to 200.0 m.
        max_drift_m: Maximum lateral drift in meters when matching lane centers between windows. Defaults to 2.0 m.
        assignment_method: How Step 5 turns the Step 4 labels into ``lane_fixed``: ``"heuristic"`` (crossovers of the
            detected lane changes, piecewise-constant segments, frame-wise conflict re-assignment) or ``"hmm"`` (hidden
            Markov model, ``processing.lanes.hmm``). Defaults to ``"hmm"`` since 1.0.
        hmm: Parameters of the ``"hmm"`` method; a dict is converted. Defaults to ``HmmConfig()``.
        resolve_conflicts: Cross-vehicle conflict resolution of Step 5 (heuristic: frame-wise re-assignment of
            overlapping vehicles and edge snapping; HMM: feasibility re-decoding). Off only for
            evaluation (to measure the effect of the resolution). Defaults to True.
        keep_unresolved_lane: Also output ``lane_fixed_unresolved``, the Step 5 labels before the conflict resolution
            (evaluation). Defaults to False.
        gmm_model: Step 4 mixture per window: ``"restricted"`` (default; Chen & Krumm 2010:
            ``n_main_lanes`` equally spaced components with one shared variance, MAP-EM with priors; plus a free
            auxiliary-lane component in zones) or ``"free"`` (GMM with 1..``n_main_lanes`` free components, BIC
            selection; the original behavior).
        gmm_prior_eta_m: ``"restricted"``: prior mean of the lane spacing (nominal lane width). Defaults to 3.75 m.
        gmm_prior_kappa: ``"restricted"``: prior strength of the spacing, ``dmu | sigma2 ~ N(eta, sigma2 / kappa)``.
            Defaults to 100.
        gmm_prior_nu: ``"restricted"``: shape parameter of the variance prior ``sigma2 ~ Inv-Gamma(nu / 2, varsigma2 /
            2)``. Defaults to 3.
        gmm_prior_varsigma2_m2: ``"restricted"``: scale of that prior (m^2; prior mean of sigma2 = varsigma2 / (nu -
            2)). Defaults to 0.25 (Chen & Krumm: 4 m^2 for GPS; drone positions have centimetre noise).
        lane_count_zones: Sections with a different number of main lanes (lane gain/drop); dicts are converted. Step 4
            uses the local lane count per window (exact for ``"restricted"``, upper bound for ``"free"``), lanes that
            end are removed from tracking at once and not extrapolated, and the HMM allows a lane only where Step 4 has
            a center for it. Defaults to none (``n_main_lanes`` everywhere).
    """

    enabled: bool = True
    n_main_lanes: int = 3
    auxiliary_lane_zones: list[AuxLaneZone] = field(default_factory=list)
    lon_step_m: float = 50.0
    window_size_m: float = 200.0
    max_drift_m: float = 2.0
    assignment_method: str = "hmm"
    hmm: HmmConfig = field(default_factory=HmmConfig)
    resolve_conflicts: bool = True
    keep_unresolved_lane: bool = False
    gmm_model: str = "restricted"
    gmm_prior_eta_m: float = 3.75
    gmm_prior_kappa: float = 100.0
    gmm_prior_nu: float = 3.0
    gmm_prior_varsigma2_m2: float = 0.25
    lane_count_zones: list[LaneCountZone] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Convert dicts to ``HmmConfig`` / ``AuxLaneZone`` / ``LaneCountZone`` and check the options.

        Raises:
            ValueError: If ``gmm_model`` or ``assignment_method`` is not an allowed value.
            TypeError: If an auxiliary-lane zone is neither a dict nor an ``AuxLaneZone``.
        """
        if isinstance(self.hmm, dict):
            self.hmm = HmmConfig(**self.hmm)
        if self.gmm_model not in GMM_MODELS:
            raise ValueError(f"lanes.gmm_model must be one of {GMM_MODELS}, got {self.gmm_model!r}")
        if self.assignment_method not in LANE_ASSIGNMENT_METHODS:
            raise ValueError(
                f"lanes.assignment_method must be one of {LANE_ASSIGNMENT_METHODS}, got {self.assignment_method!r}"
            )
        self.auxiliary_lane_zones = [
            AuxLaneZone(**zone) if isinstance(zone, dict) else zone for zone in self.auxiliary_lane_zones
        ]
        for zone in self.auxiliary_lane_zones:
            if not isinstance(zone, AuxLaneZone):
                raise TypeError(f"auxiliary_lane_zones must contain AuxLaneZone objects, got {type(zone).__name__}")
        self.lane_count_zones = [
            LaneCountZone(**zone) if isinstance(zone, dict) else zone for zone in self.lane_count_zones
        ]

    def max_main_lanes(self) -> int:
        """Return the largest number of main lanes anywhere on the section.

        Returns:
            The maximum of ``n_main_lanes`` and the ``n_lanes`` of all lane-count zones.
        """
        return max([self.n_main_lanes, *(z.n_lanes for z in self.lane_count_zones)])
