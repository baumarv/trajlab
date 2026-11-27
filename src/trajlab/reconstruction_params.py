# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Parameters of the Montanino & Punzo reconstruction, shared by the kinematics step and the configuration.

``trajlab.config`` re-exports ``MontaninoPunzoConfig`` (section ``kinematics.mp``); the processing step
``trajlab.processing.kinematics`` takes it directly. This module imports neither the configuration nor the
processing steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MontaninoPunzoConfig:
    """Parameters of the Montanino & Punzo reconstruction (``kinematics.method = "montanino_punzo"``).

    Multistep method of Montanino & Punzo (2013), Transportation Research
    Record 2390, 99-111; section and equation numbers refer to its extended
    version, Montanino & Punzo (2015), Transportation Research Part B, 80,
    82-106. The negative thresholds are printed without their minus sign in
    text extractions of the PDF; they are read as -8, -3 and -5 m/s^2.

    Attributes:
        rate_hz: Rate in Hz at which the method runs. The paper's thresholds refer to 10 Hz (dt = 0.1 s); native samples
            are averaged in 0.1 s bins on the common grid and the result is interpolated back. Defaults to 10.0 Hz.
        outlier_accel_max_mps2: Step 1 (Sec. 2.1) acceleration threshold in m/s^2. Defaults to 5.0.
        outlier_decel_min_mps2: Step 1 deceleration threshold in m/s^2. Defaults to -8.0.
        outlier_reference_points: Step 1 spline reference points on each side (1 s at 10 Hz). Defaults to 10.
        lowpass_cutoff_hz: Steps 2/4 (Sec. 2.2/2.4) Butterworth cut-off in Hz. Defaults to 0.5 (paper: 1.0; at 1.0 Hz
            many 1 s windows of drone data keep more than one jerk sign inversion).
        lowpass_order: Butterworth order. Defaults to 1.
        filter_zero_phase: Zero-phase filtering (``sosfiltfilt``; the magnitude response is applied twice) instead of
            causal filtering (not specified in the paper). Defaults to True.
        filter_padlen_sec: Zero-phase filtering only: length of the odd extension at both track ends in seconds
            (``sosfiltfilt(padtype="odd")``). None keeps the scipy default of ``3 * (2 * n_sections + 1)`` samples (0.9
            s at 10 Hz for order 1), whose start-up transient reaches about 1 m/s2 within the first and last 3-4 s; a
            longer padding does not reduce it. Defaults to None.
        edge_method: Zero-phase only: ``"pad"`` (odd extension, the behavior up to v1.0) or ``"gust"`` (Gustafsson's
            initial conditions; halves the track-end error without cutting data). Defaults to ``"pad"``.
        window_a_min_mps2: Eq. 2 a_min in m/s^2 (also the Step 3 trigger). Defaults to -3.0.
        window_a_max_mps2: Eq. 2 a_max in m/s^2. Defaults to 2.0.
        window_lookahead: Eq. 2 c, look-ahead samples. Defaults to 5.
        rec_a_min_mps2: Eq. 3i a_Rec,min in m/s^2. Defaults to -5.0.
        rec_a_max_mps2: Eq. 3i a_Rec,max in m/s^2. Defaults to 3.0.
        phi_mps2: Eq. 3g/h relaxation of the acceleration continuity in m/s^2. Defaults to 1.0.
        max_jerk_inversions: Eq. 3j D, maximum jerk sign inversions per window. Defaults to 1.
        jerk_window_sec: Eq. 3j Z in seconds (the paper's "s = 1 s"). Defaults to 1.0 s.
        max_window_sec: Longest reconstruction window in seconds before an outlier is left as it is (not in the paper).
            Defaults to 10.0 s.
        h_min_m: Eq. 2e/3l minimum spacing to the leader in meters (platoon-consistency post-pass only). Defaults to
            1.0 m.
        platoon_consistency: Run the platoon-consistency post-pass (Eq. 2e/3l) after Step 6. Defaults to False.
        max_platoon_iterations: Iterations within circular leader-follower groups in the post-pass. Defaults to 10.
        trim_track_ends_sec: If set, cut each track end whose output acceleration lies outside the Step 1 outlier bounds
            within this many seconds of the end, up to the deepest such row (Step 1 never moves the end positions; not
            in the paper). Defaults to 2.0 since 1.0 (None: off).
        trim_track_ends_fixed_sec: If set, cut this many seconds from both ends of every track, unconditionally
            (removes the start-up transient of the filter; tracks shorter than twice the cut are dropped). Defaults to
            None (off).
    """

    rate_hz: float = 10.0
    outlier_accel_max_mps2: float = 5.0
    outlier_decel_min_mps2: float = -8.0
    outlier_reference_points: int = 10
    lowpass_cutoff_hz: float = 0.5
    lowpass_order: int = 1
    filter_zero_phase: bool = True
    filter_padlen_sec: float | None = None
    edge_method: str = "pad"
    window_a_min_mps2: float = -3.0
    window_a_max_mps2: float = 2.0
    window_lookahead: int = 5
    rec_a_min_mps2: float = -5.0
    rec_a_max_mps2: float = 3.0
    phi_mps2: float = 1.0
    max_jerk_inversions: int = 1
    jerk_window_sec: float = 1.0
    max_window_sec: float = 10.0
    h_min_m: float = 1.0
    platoon_consistency: bool = False
    max_platoon_iterations: int = 10
    trim_track_ends_sec: float | None = 2.0
    trim_track_ends_fixed_sec: float | None = None

    def __post_init__(self) -> None:
        """Check ``edge_method``.

        Raises:
            ValueError: If ``edge_method`` is not ``"pad"`` or ``"gust"``.
        """
        if self.edge_method not in ("pad", "gust"):
            raise ValueError(f"kinematics.mp.edge_method must be 'pad' or 'gust', got {self.edge_method!r}")

    def reconstruction_params(self) -> dict[str, Any]:
        """Return the reconstruction parameters as flat keyword arguments.

        ``reconstruct_vehicle`` and ``reconstruct_track`` take the ``MontaninoPunzoConfig`` itself; the flat names are
        those of their signature before the parameter object (also used by the "mp" parameters of a reconstruction
        spec).

        Returns:
            Dict of the reconstruction parameters under their flat keyword names (thresholds in
            m/s^2, windows in s, ``h_min`` in m); ``rate_hz``, ``platoon_consistency``, ``max_platoon_iterations``
            and the track-end trimming are not part of it.
        """
        return dict(
            outlier_accel_max=self.outlier_accel_max_mps2,
            outlier_decel_min=self.outlier_decel_min_mps2,
            outlier_reference_points=self.outlier_reference_points,
            lowpass_cutoff_hz=self.lowpass_cutoff_hz,
            lowpass_order=self.lowpass_order,
            filter_zero_phase=self.filter_zero_phase,
            filter_padlen_s=self.filter_padlen_sec,
            filter_edge_method=self.edge_method,
            window_a_min=self.window_a_min_mps2,
            window_a_max=self.window_a_max_mps2,
            window_lookahead=self.window_lookahead,
            rec_a_min=self.rec_a_min_mps2,
            rec_a_max=self.rec_a_max_mps2,
            phi=self.phi_mps2,
            max_jerk_inversions=self.max_jerk_inversions,
            jerk_window_s=self.jerk_window_sec,
            max_window_s=self.max_window_sec,
            h_min=self.h_min_m,
        )


__all__ = ["MontaninoPunzoConfig"]
