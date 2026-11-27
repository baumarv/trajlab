# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Section ``kinematics``: Step 3, the kinematic reconstruction, with the Montanino & Punzo parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# defined without the configuration, for the kinematics step; re-exported here
from trajlab.reconstruction_params import MontaninoPunzoConfig

#: Allowed values of ``KinematicsConfig.method``.
KINEMATICS_METHODS = ("savgol", "montanino_punzo")


@dataclass
class KinematicsConfig:
    """Step 3: kinematic reconstruction (Montanino & Punzo or Savitzky-Golay).

    The smoothing window is defined in seconds (``smooth_window_sec``) and
    converted to an odd number of frames from each vehicle's own median
    sampling interval (121 frames at 30 Hz, 41 at 10 Hz). If
    ``smooth_window_frames`` is set, that fixed frame count wins for every
    vehicle.

    ``method`` selects how the longitudinal kinematics are derived:
    ``"montanino_punzo"`` (default; the multistep reconstruction of
    Montanino & Punzo (2013, 2015), parameters in ``mp``) or ``"savgol"``
    (Savitzky-Golay, kept for comparison). The lateral position is always smoothed with Savitzky-Golay.

    Attributes:
        enabled: Run the step. Defaults to True.
        smooth_window_sec: Savitzky-Golay window in seconds. Defaults to 4.0 s.
        smooth_window_frames: Explicit window in frames; wins over ``smooth_window_sec`` when set. Defaults to None.
        poly_order: Polynomial order. Quadratic, because a cubic leaves visible ripples in the acceleration. Defaults to
            2.
        max_reversal_m: Backward motion in meters above which a track is discarded as a tracking error. Defaults to 15.0
            m.
        frame_rate: Nominal recording frame rate in Hz, used by ``get_smooth_window_frames`` when no rate is given.
            Defaults to 30.0 Hz.
        method: ``"montanino_punzo"`` or ``"savgol"``. Defaults to ``"montanino_punzo"``.
        lateral_smooth_window_sec: Savitzky-Golay window in seconds for ``pos_lat`` with the ``montanino_punzo`` method;
            ``None`` uses the same window as the longitudinal smoothing (``smooth_window_sec`` /
            ``smooth_window_frames``), i.e. exactly the lateral smoothing of the ``savgol`` method. Defaults to None.
        mp: Parameters of the ``montanino_punzo`` method; a dict is converted. Defaults to
            ``MontaninoPunzoConfig()``.
        reconstruction: Alternative longitudinal reconstruction used in place of the Montanino & Punzo steps of the
            ``montanino_punzo`` method (same 10 Hz grid, same write-back), e.g. ``{"method": "tv", "params": {"lam":
            0.03, "order": 3}}`` or with ``"params_by_speed": [[20.0, {...}], [null, {...}]]`` (upper speed bound in m/s
            per entry, chosen by the vehicle's median speed); see
            ``processing.kinematics.filters.track_kinematics``. Chosen per dataset by the synthetic recovery test.
            Mandatory keys: ``admissible_v_bands`` (speed bands that passed the counter-check) and ``edge_s``
            (track-edge exclusion); the output gets the columns ``recon_admissible`` and ``recon_edge``. Defaults to
            None (Montanino & Punzo).
        spatial_correction: Removes a spatially fixed position error before the longitudinal reconstruction:
            ``{"profiles": "<parquet>"}``, a table from
            ``processing.kinematics.spatial_correction.estimate_spatial_bias`` for this recording and direction
            (estimated from the raw positions and the lanes of a first run). Only lanes that passed the time-half
            cross-validation are corrected; the column ``spatial_corrected`` flags the corrected rows. Defaults to None
            (off).
    """

    enabled: bool = True
    smooth_window_sec: float = 4.0
    smooth_window_frames: int | None = None
    poly_order: int = 2
    max_reversal_m: float = 15.0
    frame_rate: float = 30.0
    method: str = "montanino_punzo"
    lateral_smooth_window_sec: float | None = None
    mp: MontaninoPunzoConfig = field(default_factory=MontaninoPunzoConfig)
    reconstruction: dict[str, Any] | None = None
    spatial_correction: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Convert a dict ``mp`` to ``MontaninoPunzoConfig``, check ``method`` and ``reconstruction``.

        Raises:
            ValueError: If ``method`` is not in ``KINEMATICS_METHODS`` (``validate_reconstruction_spec`` raises for
                an invalid ``reconstruction``).
        """
        if isinstance(self.mp, dict):
            self.mp = MontaninoPunzoConfig(**self.mp)
        if self.method not in KINEMATICS_METHODS:
            raise ValueError(f"kinematics.method must be one of {KINEMATICS_METHODS}, got {self.method!r}")
        if self.reconstruction:
            from trajlab.processing.kinematics.filters import validate_reconstruction_spec

            validate_reconstruction_spec(self.reconstruction)

    def get_smooth_window_frames(self, fs: float | None = None) -> int:
        """Return the Savitzky-Golay window in frames for a sampling rate ``fs``.

        Args:
            fs: Sampling rate [Hz]. None or not positive: ``frame_rate``.

        Returns:
            ``smooth_window_frames`` if set, else ``smooth_window_sec * fs`` rounded to an odd number of at least 5
            frames.
        """
        if self.smooth_window_frames is not None:
            return self.smooth_window_frames
        rate = fs if (fs is not None and fs > 0) else self.frame_rate
        n_fr = int(round(self.smooth_window_sec * rate))
        if n_fr % 2 == 0:
            n_fr += 1
        return max(5, n_fr)
