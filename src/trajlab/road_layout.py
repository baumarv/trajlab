# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Road layout of a site: auxiliary-lane zones, lane-count zones and the number of main lanes.

The zones are entered per site in ``pos_lon`` [m] along the direction of travel; lane 0 = auxiliary or ramp lane,
1 = rightmost main lane. The processing steps take a ``LaneLayout``; the configuration (``trajlab.config``,
section ``lanes``) re-exports the same classes. This module imports neither the configuration nor the processing
steps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

#: Allowed values of ``AuxLaneZone.kind``. ``weaving``: one auxiliary lane from an on-ramp to the next off-ramp. The
#: kind documents the zone; the processing steps treat every kind alike.
AUX_LANE_ZONE_KINDS = ("on_ramp", "off_ramp", "acceleration", "deceleration", "weaving")


@dataclass
class AuxLaneZone:
    """A longitudinal section of the road with an auxiliary lane (lane 0).

    Zones are entered by hand per site, e.g. from aerial images.

    Attributes:
        lon_start: Start of the zone in ``pos_lon`` meters (after Step 1, i.e. measured in the direction of travel).
        lon_end: End of the zone in ``pos_lon`` meters.
        kind: One of ``"on_ramp"``, ``"off_ramp"``, ``"acceleration"``, ``"deceleration"``, ``"weaving"``.
            Defaults to ``"acceleration"``.
    """

    lon_start: float
    lon_end: float
    kind: str = "acceleration"

    def __post_init__(self) -> None:
        """Check the zone limits and the kind.

        Raises:
            ValueError: If ``lon_end <= lon_start`` or ``kind`` is not in ``AUX_LANE_ZONE_KINDS``.
        """
        if self.lon_end <= self.lon_start:
            raise ValueError(f"AuxLaneZone needs lon_start < lon_end, got {self.lon_start}, {self.lon_end}")
        if self.kind not in AUX_LANE_ZONE_KINDS:
            raise ValueError(f"AuxLaneZone.kind must be one of {AUX_LANE_ZONE_KINDS}, got {self.kind!r}")

    def contains(self, pos_lon: float | np.ndarray | pd.Series) -> bool | np.ndarray | pd.Series:
        """Return whether ``pos_lon`` lies inside the zone (bounds included).

        Args:
            pos_lon: Longitudinal position(s) [m] (scalar, array or Series).

        Returns:
            A boolean (scalar, array or Series) of the same shape as ``pos_lon``.
        """
        return (pos_lon >= self.lon_start) & (pos_lon <= self.lon_end)


@dataclass
class LaneCountZone:
    """A longitudinal section with a different number of main lanes (lane gain or lane drop).

    Outside all zones ``LanesConfig.n_main_lanes`` applies. Zones are entered per site, e.g. from
    aerial images. Lane numbers stay those of the widest cross-section (lane 1 =
    rightmost main lane present anywhere); a lane that ends or starts keeps its number.

    Attributes:
        lon_start: Start of the zone in ``pos_lon`` meters.
        lon_end: End of the zone in ``pos_lon`` meters.
        n_lanes: Number of main lanes inside the zone (>= 1); converted to int.
        side: Side on which lanes are added or missing compared with ``n_main_lanes``: ``"left"`` (default; the right
            road edge is unchanged) or ``"right"`` (the right road edge moves; the alignment compensates so that lane
            numbers stay those of the widest cross-section).
        taper_m: Length (m) of the transition before ``lon_start`` and after ``lon_end`` over which the right-side
            compensation of the alignment ramps linearly (lane taper). Defaults to 0 (step at the zone limits; the zone
            must then start where the lane has physically ended).
    """

    lon_start: float
    lon_end: float
    n_lanes: int
    side: str = "left"
    taper_m: float = 0.0

    def __post_init__(self) -> None:
        """Check the zone, convert ``n_lanes`` to int.

        Raises:
            ValueError: If ``lon_end <= lon_start``, ``n_lanes < 1`` or ``side`` is not ``"left"`` / ``"right"``.
        """
        if self.lon_end <= self.lon_start:
            raise ValueError(f"LaneCountZone needs lon_start < lon_end, got {self.lon_start}, {self.lon_end}")
        if int(self.n_lanes) < 1:
            raise ValueError(f"LaneCountZone.n_lanes must be >= 1, got {self.n_lanes}")
        if self.side not in ("left", "right"):
            raise ValueError(f"LaneCountZone.side must be 'left' or 'right', got {self.side!r}")
        self.n_lanes = int(self.n_lanes)

    def contains(self, pos_lon: float | np.ndarray | pd.Series) -> bool | np.ndarray | pd.Series:
        """Return whether ``pos_lon`` lies inside the zone (bounds included).

        Args:
            pos_lon: Longitudinal position(s) [m] (scalar, array or Series).

        Returns:
            A boolean (scalar, array or Series) of the same shape as ``pos_lon``.
        """
        return (pos_lon >= self.lon_start) & (pos_lon <= self.lon_end)


def lanes_at(pos_lon: float | np.ndarray, default: int, zones: Sequence[LaneCountZone] | None) -> int | np.ndarray:
    """Return the number of main lanes at ``pos_lon``.

    Args:
        pos_lon: Longitudinal position(s) [m], scalar or array.
        default: Number of main lanes outside all zones (``LanesConfig.n_main_lanes``).
        zones: Lane-count zones; a later zone wins where zones overlap. None or empty: ``default`` everywhere.

    Returns:
        An int for a scalar ``pos_lon``, else an int array of the same shape.
    """
    out = np.full(np.shape(pos_lon), int(default), dtype=int)
    for zone in zones or []:
        out = np.where(zone.contains(np.asarray(pos_lon, dtype=float)), zone.n_lanes, out)
    return out if np.ndim(pos_lon) else int(out)


@dataclass
class LaneLayout:
    """Number of main lanes and the zones of one direction of a site, as the processing steps take them.

    Attributes:
        n_main_lanes: Number of main lanes outside all lane-count zones. Defaults to 3.
        auxiliary_lane_zones: Sections with an auxiliary lane (lane 0); dicts are converted. Defaults to none.
        lane_count_zones: Sections with a different number of main lanes; dicts are converted. Defaults to none.
    """

    n_main_lanes: int = 3
    auxiliary_lane_zones: Sequence[AuxLaneZone] = field(default_factory=list)
    lane_count_zones: Sequence[LaneCountZone] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Convert zone dicts to ``AuxLaneZone`` / ``LaneCountZone`` (lists of zones)."""
        self.auxiliary_lane_zones = [_zone(AuxLaneZone, z) for z in self.auxiliary_lane_zones]
        self.lane_count_zones = [_zone(LaneCountZone, z) for z in self.lane_count_zones]

    def max_main_lanes(self) -> int:
        """Return the largest number of main lanes anywhere on the section.

        Returns:
            The maximum of ``n_main_lanes`` and the ``n_lanes`` of all lane-count zones.
        """
        return max([self.n_main_lanes, *(z.n_lanes for z in self.lane_count_zones)])


def _zone(cls: type[Any], zone: Any) -> Any:  # Any: a zone class and a zone or its dict
    """Return ``zone`` as an instance of ``cls`` (a dict is converted)."""
    return cls(**zone) if isinstance(zone, dict) else zone


__all__ = ["AUX_LANE_ZONE_KINDS", "AuxLaneZone", "LaneCountZone", "LaneLayout", "lanes_at"]
