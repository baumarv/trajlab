# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Synthetic scenarios degraded with a measured error model (for the perspective-correction tests).

``degraded_scenario`` builds a synthetic road (straight, three lanes), shifts the HGV positions by a
perspective offset and degrades all positions with the error model in ``fixtures/error_model_drone.json``
(AR(1) position noise and outlier bursts fitted to drone data; aggregate parameters only).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from trajlab.io.synthetic import Scenario

#: The measured error model of the degradation.
ERROR_MODEL = Path(__file__).parent / "fixtures" / "error_model_drone.json"

#: Share of HGVs in the battery families, and the mean perspective offsets [m].
HGV_SHARE = 0.25
HGV_OFFSET_M = 1.2
HGV_LANES_OFFSETS_M = (1.2, 1.6)
VEHICLE_LATERAL_SD_M = 0.25  # per-vehicle position within the lane (typical lane-keeping spread)
HGV_OFFSET_SD_M = 0.3  # per-HGV spread of the perspective offset (height, position in the image)


def family_hgv_lanes(fps: float, noise: float, seed: int) -> tuple[Scenario, dict[str, Any]]:
    """Build lane 1 HGVs (2/3) and cars at 22 m/s, lane 2 cars at 30 m/s, lane 3 cars at 35 m/s (90 s, 1000 m).

    Constant speed per lane: there is no true in-lane overtaking, so every one found is an error.

    Args:
        fps: Sampling rate [Hz].
        noise: Position-noise standard deviation [m].
        seed: Seed; also shifts the vehicles within the gap.

    Returns:
        The scenario and its configuration overrides (none).
    """
    from trajlab.io.synthetic import Vehicle, make_scenario

    road, dur = 1000.0, 90.0
    vehicles, vid = [], 1
    for lane, speed, gap, cls, length in ((1, 22.0, 80.0, "Heavy Vehicle", 16.5), (2, 30.0, 60.0, "Car", 4.5),
                                          (3, 35.0, 90.0, "Car", 4.5)):  # fmt: skip
        for k, x0 in enumerate(np.arange(road, -speed * dur - gap, -gap) + (seed * 7.0) % gap):
            car = cls != "Car" and k % 3 == 2  # lane 1: every third vehicle a car (the offset needs both)
            vehicles.append(Vehicle(id=vid, lane=lane, x0=float(x0), speed=speed, length=4.5 if car else length,
                                    vclass="Car" if car else cls))  # fmt: skip
            vid += 1
    return make_scenario(vehicles, road, dur, fps, noise, seed), {}


#: Seeds and sampling rate [Hz] of the degraded scenarios.
SEEDS = range(5)
RATE_HZ = 10.0


def degraded_scenario(family: str, seed: int, offset_m: float = HGV_OFFSET_M) -> tuple[Scenario, dict[str, Any]]:
    """Build a battery scenario with perspective-offset HGVs and degraded positions.

    Every vehicle gets its own lateral position within the lane; HGVs (the class ``Heavy Vehicle`` in
    ``hgv_lanes``, else a random ``HGV_SHARE``) are shifted to the left by about ``offset_m``. All positions are
    then degraded with the error model of ``ERROR_MODEL``.

    Args:
        family: ``"hgv_lanes"`` or a family of ``synthetic_battery.FAMILIES``.
        seed: Seed of the scenario, the HGV choice, the shifts and the degradation.
        offset_m: Mean perspective offset of the HGVs [m].

    Returns:
        The scenario (with the degraded trajectories) and its configuration overrides.
    """
    from trajlab.analysis.quality import synthetic_battery as sb
    from trajlab.analysis.quality.degradation import ErrorModel, degrade

    builder = family_hgv_lanes if family == "hgv_lanes" else sb.FAMILIES[family]
    scenario, family_cfg = builder(RATE_HZ, 0.0, 1000 + seed)
    gdf = scenario.gdf.copy()
    if family == "hgv_lanes":
        hgv = set(gdf.loc[gdf["class"] == "Heavy Vehicle", "id"])
    else:
        rng = np.random.default_rng(seed)
        ids = np.sort(gdf["id"].unique())
        hgv = set(rng.choice(ids, size=max(1, int(HGV_SHARE * len(ids))), replace=False))
        gdf["class"] = np.where(gdf["id"].isin(hgv), "Heavy Vehicle", gdf["class"])
    (x0, y0), (x1, y1) = scenario.ref_line.coords[0], scenario.ref_line.coords[-1]
    nx, ny = -(y1 - y0), x1 - x0  # left normal of the (straight) reference line
    norm = np.hypot(nx, ny)
    rng_v = np.random.default_rng(10_000 + seed)
    vid = np.sort(gdf["id"].unique())
    is_hgv = np.isin(vid, list(hgv))
    own_shift = rng_v.normal(0.0, VEHICLE_LATERAL_SD_M, len(vid))
    own_shift += np.where(is_hgv, rng_v.normal(offset_m, HGV_OFFSET_SD_M, len(vid)), 0.0)
    shift = gdf["id"].map(dict(zip(vid, own_shift))).to_numpy()
    gdf = gdf.set_geometry(gdf.geometry.translate(0, 0))  # copy
    gdf["geometry"] = [type(p)(p.x + s * nx / norm, p.y + s * ny / norm) for p, s in zip(gdf.geometry, shift)]
    model = ErrorModel.from_json(ERROR_MODEL)
    gdf = degrade(gdf, model, seed=seed, ref_line=scenario.ref_line)
    scenario.gdf = gdf
    return scenario, family_cfg
