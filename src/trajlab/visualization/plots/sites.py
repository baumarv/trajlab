# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Site maps: lateral density along the road and the auxiliary-lane occupancy."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd

from trajlab import conventions as C
from trajlab.visualization.style import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def lateral_density(
    points: pd.DataFrame,
    x: str = C.POS_LON,
    y: str = C.POS_LAT,
    bins: int | tuple[int, int] = (300, 120),
    ax: Axes | None = None,
    zones: Iterable[Mapping[str, float]] | None = None,
) -> tuple[Figure, Axes]:
    """Plot the 2-D density of the lateral position along the road (log colour scale), auxiliary-lane zones shaded.

    Args:
        points: Trajectory points with the columns ``x`` and ``y``.
        x: Longitudinal position column [m].
        y: Lateral position column [m].
        bins: Histogram bins (longitudinal, lateral).
        ax: Axes to draw into; a new figure when None.
        zones: Auxiliary-lane zones with ``lon_start`` and ``lon_end`` [m], shaded.

    Returns:
        ``(fig, ax)``.
    """
    import matplotlib

    fig, ax = new_axes(ax, figsize=(10, 3.5))
    ax.hist2d(points[x], points[y], bins=bins, cmap="magma_r", norm=matplotlib.colors.LogNorm())
    for z in zones or []:
        ax.axvspan(z["lon_start"], z["lon_end"], color="c", alpha=0.15)
    ax.set(xlabel=x, ylabel=y)
    return fig, ax


def occupancy_profile(
    points: pd.DataFrame,
    edge: float | npt.ArrayLike,
    x: str = C.POS_LON,
    y: str = C.POS_LAT,
    bin_m: float = 20.0,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot the share [%] of the points right of a lateral edge per bin along the road.

    Args:
        points: Trajectory points with the columns ``x`` and ``y``.
        edge: Lateral edge [m]; a point is beyond it when its ``y`` is below it. Scalar or one value per point.
        x: Longitudinal position column [m].
        y: Lateral position column [m].
        bin_m: Bin length along the road [m].
        ax: Axes to draw into; a new figure when None.

    Returns:
        ``(fig, ax)``.
    """
    fig, ax = new_axes(ax, figsize=(10, 2.5))
    beyond = points[y].to_numpy() < np.asarray(edge)
    b = np.floor(points[x].to_numpy() / bin_m) * bin_m
    share = pd.Series(beyond).groupby(b).mean() * 100
    ax.plot(share.index, share.to_numpy(), "k-", lw=0.8)
    ax.set(xlabel=x, ylabel="beyond edge [%]")
    return fig, ax
