# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Correct the lateral perspective displacement of tall vehicles (optional step after the projection).

See ``trajlab.processing.perspective.model`` for the model and its
estimation: the box centre of a vehicle of class group ``g`` is displaced
laterally by ``kappa_g * (d - d_c)`` relative to a car, with ``d_c`` the
lateral position of the camera's ground point. The correction subtracts
this displacement from ``pos_lat``. Cars (``kappa = 0``) and classes without
a ``kappa`` are unchanged. The longitudinal component is not corrected: it
needs the camera's longitudinal position, which is unknown in general.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from trajlab import conventions as C
from trajlab.analysis.quality.lane_metrics import HGV_CLASSES, MOTORCYCLE_CLASSES, class_group
from trajlab.typing import TrackFrame

logger = logging.getLogger(__name__)


def apply_lateral_perspective_correction(df: TrackFrame, kappa: Mapping[str, float], d_c_m: float) -> TrackFrame:
    """Remove the displacement ``kappa_g * (d - d_c_m)`` from ``pos_lat`` of every row of class group ``g``.

    The model displaces the *true* position ``d``: ``d_obs = d + kappa (d -
    d_c)``, so the correction is the exact inverse ``d = d_obs - kappa / (1 +
    kappa) * (d_obs - d_c)``.

    Args:
        df: Projected rows with ``pos_lat`` [m] and ``class``.
        kappa: Class group (``"hgv"``, ``"car"``, ``"motorcycle"``) -> kappa [-]; groups with kappa 0 are
            unchanged.
        d_c_m: Lateral position [m] of the camera's ground point in the same ``pos_lat`` frame.

    Returns:
        A copy of ``df`` with corrected ``pos_lat`` (unchanged, with a logged warning, without ``class`` column or
        without ``kappa``).
    """
    out = df.copy()
    if C.CLASS not in out.columns or not kappa:
        logger.warning("Perspective correction skipped: no class column or no kappa")
        return out
    groups = out[C.CLASS].map(lambda c: class_group(c, HGV_CLASSES, MOTORCYCLE_CLASSES))
    lat = out[C.POS_LAT].to_numpy(dtype=float, copy=True)
    for group, k in kappa.items():
        mask = (groups == group).to_numpy()
        if k and mask.any():
            # Exact inverse of d_obs = d + k (d - d_c): d = d_obs - k / (1 + k) * (d_obs - d_c).
            lat[mask] = lat[mask] - k / (1.0 + k) * (lat[mask] - d_c_m)
            logger.info(f"Perspective correction: {group} kappa={k:.4f}, d_c={d_c_m:.2f} m, {int(mask.sum())} rows")
    out[C.POS_LAT] = lat
    return out


def apply_constant_class_offset(df: TrackFrame, offset_m: Mapping[str, float]) -> TrackFrame:
    """Subtract one constant lateral shift per class group from ``pos_lat`` (ablation alternative to the model).

    Args:
        df: Projected rows with ``pos_lat`` [m] and ``class``.
        offset_m: Class group -> shift [m], e.g. the median HGV-minus-car offset.

    Returns:
        A copy of ``df`` with corrected ``pos_lat`` (unchanged without ``class`` column or without offsets).
    """
    out = df.copy()
    if C.CLASS not in out.columns or not offset_m:
        return out
    groups = out[C.CLASS].map(lambda c: class_group(c, HGV_CLASSES, MOTORCYCLE_CLASSES))
    lat = out[C.POS_LAT].to_numpy(dtype=float, copy=True)
    for group, shift in offset_m.items():
        mask = (groups == group).to_numpy()
        lat[mask] -= shift
        logger.info(f"Constant class offset: {group} {shift:+.2f} m, {int(mask.sum())} rows")
    out[C.POS_LAT] = lat
    return out
