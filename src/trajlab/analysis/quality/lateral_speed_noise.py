# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Noise of the smoothed lateral speed of lane keepers, the lower bound for the lane-change detector threshold.

The lane-change detector (``docs/pipeline/07_lane_change_detection.md``) opens an interval where the smoothed
lateral speed exceeds ``lane_change.lat_speed_threshold_mps``. A vehicle that keeps its lane has no lateral speed
except measurement noise and small corrections within the lane. If the threshold lies below this noise, the
detector opens intervals on lane keepers too, and the intervals of real lane changes start early and end late.

``compute_lateral_speed_noise`` measures the noise where it is free of manoeuvres: on the *lane keepers*, the
vehicles whose lane label does not change over their whole trajectory. The lateral speed is smoothed exactly as the
detector smooths it (``trajlab.processing.lane_changes.smooth_lateral_speed`` with the settings of the
``lane_change`` section). The 95th percentile of its absolute value, rounded to 0.05 m/s, is the rule of the
``ngsim`` preset for the threshold (``docs/adapting_configuration.md``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.analysis.quality.lane_metrics import label_transitions
from trajlab.config import LaneChangeConfig
from trajlab.processing.lane_changes import smooth_lateral_speed
from trajlab.typing import TrackFrame

__all__ = ["LateralSpeedNoise", "compute_lateral_speed_noise"]


@dataclass(frozen=True)
class LateralSpeedNoise:
    """Distribution of the smoothed lateral speed of the lane keepers.

    Attributes:
        quantile: Quantile level that was measured [-], 0 … 1.
        speed_mps: That quantile of the absolute smoothed lateral speed [m/s].
        share_above_threshold: Share of the lane-keeper samples whose absolute smoothed lateral speed exceeds the
            configured ``lat_speed_threshold_mps`` [-], 0 … 1.
        threshold_mps: The configured detector threshold the share refers to [m/s].
        n_lane_keepers: Vehicles without a label change that have a lateral speed.
        n_vehicles: Vehicles in the input.
        n_samples: Lane-keeper samples with a lateral speed.
    """

    quantile: float
    speed_mps: float
    share_above_threshold: float
    threshold_mps: float
    n_lane_keepers: int
    n_vehicles: int
    n_samples: int


def compute_lateral_speed_noise(
    tracks: TrackFrame,
    config: LaneChangeConfig | None = None,
    *,
    lane_col: str = C.LANE_FIXED,
    quantile: float = 0.95,
) -> LateralSpeedNoise:
    """Measure the smoothed lateral speed of the vehicles that keep their lane.

    A lane keeper is a vehicle without any transition of ``lane_col`` (``label_transitions``: unassigned samples,
    lane -1, are skipped). Its lateral speed is ``pos_lat`` differentiated and smoothed per vehicle as the detector
    does it, with the filter widths of ``config``.

    Args:
        tracks: Trajectories (``TrackFrame``) with ``id``, ``datum``, ``pos_lat`` [m] and ``lane_col``; usually the
            pipeline output, whose ``pos_lat`` is the position the detector saw.
        config: Detector settings: filter widths and the threshold the share refers to. Defaults to
            ``LaneChangeConfig()``.
        lane_col: Lane label that defines the lane keepers.
        quantile: Quantile level of the absolute lateral speed [-], 0 … 1.

    Returns:
        The quantile, the share of samples above the threshold and the counts; ``speed_mps`` and
        ``share_above_threshold`` are NaN if no vehicle keeps its lane.

    Raises:
        ValueError: If ``quantile`` is not in [0, 1].
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    config = config or LaneChangeConfig()
    changed = set(label_transitions(tracks, lane_col)[C.ID])
    keepers = tracks[~tracks[C.ID].isin(changed)].sort_values([C.ID, C.TIME])
    speeds = []
    for _, track in keepers.groupby(C.ID, sort=False):
        t_s = (track[C.TIME] - track[C.TIME].iloc[0]).dt.total_seconds().to_numpy()
        v_lat = smooth_lateral_speed(
            t_s, track[C.POS_LAT].to_numpy(dtype=float), config.median_kernel_sec, config.sewma_halfwidth_sec,
            config.effective_sewma_width_sec(),
        )  # fmt: skip
        if np.isfinite(v_lat).any():
            speeds.append(np.abs(v_lat[np.isfinite(v_lat)]))
    all_speeds = np.concatenate(speeds) if speeds else np.array([np.nan])
    return LateralSpeedNoise(
        quantile=quantile,
        speed_mps=float(np.quantile(all_speeds, quantile)),
        share_above_threshold=float(np.mean(all_speeds > config.lat_speed_threshold_mps)) if speeds else np.nan,
        threshold_mps=config.lat_speed_threshold_mps,
        n_lane_keepers=len(speeds),
        n_vehicles=int(pd.Series(tracks[C.ID]).nunique()),
        n_samples=sum(len(v) for v in speeds),
    )
