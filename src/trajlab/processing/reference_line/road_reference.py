# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Represent a road reference line and map points to and from its Frenet coordinates.

``RoadReference`` is a densely sampled reference line (arc length ``s``, map coordinates ``x`` / ``y``, heading,
curvature) with three sources:

* ``from_opendrive_road``: the reference line of one OpenDRIVE road (``io.opendrive``);
* ``from_polyline``: any ordered point sequence, smoothed by a cubic smoothing spline;
* ``from_trajectories``: estimated from vehicle positions of one travel direction, for sites without a map. Starting
  from an initial line (the pipeline's ``estimate_ref_lines`` or a principal-axis line), the points are projected, the
  median lateral offset is taken in bins along ``s`` (robust to lane changes and outliers), the line is shifted by it
  along its normals and smoothed again; this is repeated, so curved roads converge (a fixed principal axis does not).

``project`` maps points to (s, d) (d positive to the left of the line's direction), ``to_xy`` maps back,
``curvature_at`` gives the signed curvature, ``line`` a shapely ``LineString`` for the pipeline's projection step
(``processing.reference_line.projection.project_onto_centerline``), and ``lane_layout`` projects OpenDRIVE lane
boundaries into the frame. ``lateral_kinematics`` gives the lateral speed and acceleration in the Frenet frame, free
of the centripetal term a curved road adds to Cartesian derivatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.spatial import cKDTree

from trajlab.processing.kinematics.savgol import odd_window
from trajlab.typing import FloatArray

#: Numerical guard [m]: zero-length segments and the inclusive end of the arc-length grid.
EPS = 1e-9
#: Distance tolerance [m]: duplicate points of a polyline and points on the ends of the line.
TOL_M = 1e-6


@dataclass
class RoadReference:
    """Densely sampled reference line with arc length, heading and curvature.

    Attributes:
        s: Arc length of the samples [m], increasing.
        x: Map x coordinate of the samples [m].
        y: Map y coordinate of the samples [m].
        hdg: Heading of the line [rad], unwrapped.
        kappa: Signed curvature [1/m] (positive for a left turn).
    """

    s: FloatArray
    x: FloatArray
    y: FloatArray
    hdg: FloatArray
    kappa: FloatArray

    def __post_init__(self) -> None:
        """Build the k-d tree of the samples used by ``project``."""
        self._tree = cKDTree(np.column_stack([self.x, self.y]))

    @property
    def length(self) -> float:
        """Length of the line [m]."""
        return float(self.s[-1] - self.s[0])

    # construction -----------------------------------------------------------------------------------------------
    @classmethod
    def from_samples(cls, x: npt.ArrayLike, y: npt.ArrayLike, ds: float = 0.5) -> RoadReference:
        """Resample an ordered, smooth point sequence to arc-length steps ``ds`` [m]; heading and curvature from it.

        Args:
            x: Map x coordinates [m] of the ordered points.
            y: Map y coordinates [m].
            ds: Arc-length step [m].

        Returns:
            The reference line starting at ``s = 0``.
        """
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        seg = np.hypot(np.diff(x), np.diff(y))
        keep = np.r_[True, seg > EPS]
        x, y = x[keep], y[keep]
        s0 = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        s = np.arange(0.0, s0[-1] + EPS, ds)
        xs, ys = np.interp(s, s0, x), np.interp(s, s0, y)
        dx, dy = np.gradient(xs, s), np.gradient(ys, s)
        hdg = np.unwrap(np.arctan2(dy, dx))
        kappa = np.gradient(hdg, s)
        return cls(s, xs, ys, hdg, kappa)

    @classmethod
    def from_polyline(cls, xy: npt.ArrayLike, smooth_m: float = 0.5, ds: float = 0.5) -> RoadReference:
        """Fit a smoothing spline through ordered points (cubic, linear for up to 3 points).

        Args:
            xy: Ordered points (n x 2) [m].
            smooth_m: RMS deviation [m] the spline may have from the points.
            ds: Arc-length step of the result [m].

        Returns:
            The reference line.
        """
        xy = np.asarray(xy, dtype=float)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        xy = xy[np.r_[True, seg > TOL_M]]
        u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        k = 3 if len(u) > 3 else 1
        sx = UnivariateSpline(u, xy[:, 0], k=k, s=len(u) * smooth_m**2)
        sy = UnivariateSpline(u, xy[:, 1], k=k, s=len(u) * smooth_m**2)
        uu = np.linspace(0.0, u[-1], max(int(u[-1] / (ds / 4)), 10))
        return cls.from_samples(sx(uu), sy(uu), ds)

    @classmethod
    def from_opendrive_road(cls, road: Any, ds: float = 0.5) -> RoadReference:  # Any: io.opendrive.Road
        """Build the reference line of one OpenDRIVE road, resampled to arc-length steps ``ds``.

        The road's plan view is sampled at ``ds / 2`` and passed to ``from_samples``.

        Args:
            road: An ``io.opendrive.Road`` (anything with a ``sample(step)`` method returning ``x`` / ``y`` [m]).
            ds: Arc-length step of the result [m].

        Returns:
            The reference line starting at ``s = 0``.
        """
        r = road.sample(ds / 2)
        return cls.from_samples(r["x"].to_numpy(), r["y"].to_numpy(), ds)

    @classmethod
    def from_trajectories(
        cls,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        initial: RoadReference | None = None,
        bin_m: float = 5.0,
        smooth_m: float = 0.3,
        iterations: int = 4,
        min_points: int = 10,
        ds: float = 0.5,
    ) -> RoadReference:
        """Estimate a robust reference from the positions of one travel direction (see module docstring).

        The result runs along the median lateral position of all points (the middle of the used carriageway).

        Args:
            x: Map x coordinates of the vehicle positions [m].
            y: Map y coordinates [m].
            initial: Starting line; None uses the principal axis of the points between their 0.1 % and 99.9 %
                quantiles (its direction is the sign of the first singular vector, not checked against travel).
            bin_m: Bin length along ``s`` [m] for the median lateral offset.
            smooth_m: RMS deviation [m] of the smoothing spline per iteration.
            iterations: Maximum number of shift-and-smooth iterations (stops early with fewer than 4 bins).
            min_points: Minimum number of points per bin.
            ds: Arc-length step [m].

        Returns:
            The reference line.
        """
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if initial is None:
            c = np.array([x.mean(), y.mean()])
            _, _, vt = np.linalg.svd(np.column_stack([x, y]) - c, full_matrices=False)
            ax = vt[0]
            proj = (np.column_stack([x, y]) - c) @ ax
            lo, hi = np.quantile(proj, [0.001, 0.999])
            initial = cls.from_samples(c[0] + np.array([lo, hi]) * ax[0], c[1] + np.array([lo, hi]) * ax[1], ds)
        ref = initial
        for _ in range(iterations):
            s, d = ref.project(x, y)
            inside = (s > ref.s[0] + TOL_M) & (s < ref.s[-1] - TOL_M)
            bins = np.arange(ref.s[0], ref.s[-1] + bin_m, bin_m)
            k = np.digitize(s[inside], bins)
            df = pd.DataFrame({"k": k, "s": s[inside], "d": d[inside]})
            g = df.groupby("k").agg(s=("s", "median"), d=("d", "median"), n=("d", "size"))
            g = g[g["n"] >= min_points]
            if len(g) < 4:
                break
            px, py = ref.to_xy(g["s"].to_numpy(), g["d"].to_numpy())
            # extend to the extent of the points along the line (the initial line may be too short)
            ref = cls.from_polyline(np.column_stack([px, py]), smooth_m=smooth_m, ds=ds)
        return ref

    # mapping ----------------------------------------------------------------------------------------------------
    def project(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Map points to Frenet coordinates.

        Args:
            x: Map x coordinates [m].
            y: Map y coordinates [m].

        Returns:
            ``(s, d)``: arc length [m] of the foot point on the polyline (extrapolated linearly beyond the ends) and
            signed lateral offset [m] (positive to the left of the line's direction).
        """
        x, y = np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(y, dtype=float))
        _, i = self._tree.query(np.column_stack([x, y]))
        n = len(self.s)
        best_s, best_d, best_e = np.zeros(len(x)), np.zeros(len(x)), np.full(len(x), np.inf)
        for j in (i - 1, i):  # the two segments around the nearest sample
            j = np.clip(j, 0, n - 2)
            ax, ay = self.x[j], self.y[j]
            bx, by = self.x[j + 1], self.y[j + 1]
            vx, vy = bx - ax, by - ay
            L2 = vx**2 + vy**2
            u = ((x - ax) * vx + (y - ay) * vy) / L2
            # clip to the segment, but extrapolate before the first and after the last sample
            u = np.clip(u, np.where(j == 0, -np.inf, 0.0), np.where(j == n - 2, np.inf, 1.0))
            fx, fy = ax + u * vx, ay + u * vy
            e = np.hypot(x - fx, y - fy)
            L = np.sqrt(L2)
            sd = np.sign(vx * (y - ay) - vy * (x - ax))
            better = e < best_e
            best_s = np.where(better, self.s[j] + u * L, best_s)
            best_d = np.where(better, np.where(sd == 0, 1.0, sd) * e, best_d)
            best_e = np.where(better, e, best_e)
        return best_s, best_d

    def to_xy(self, s: npt.ArrayLike, d: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Map Frenet coordinates back to map coordinates (position and heading interpolated along the line).

        Args:
            s: Arc length [m].
            d: Signed lateral offset [m], positive to the left of the line's direction.

        Returns:
            ``(x, y)``: map coordinates [m].
        """
        s, d = np.asarray(s, dtype=float), np.asarray(d, dtype=float)
        xs, ys, h = np.interp(s, self.s, self.x), np.interp(s, self.s, self.y), np.interp(s, self.s, self.hdg)
        return xs - d * np.sin(h), ys + d * np.cos(h)

    def curvature_at(self, s: npt.ArrayLike) -> FloatArray:
        """Return the signed curvature of the line at the given arc lengths.

        Args:
            s: Arc lengths [m].

        Returns:
            Curvature [1/m] (positive for a left turn), interpolated linearly and constant beyond the ends.
        """
        return np.interp(np.asarray(s, dtype=float), self.s, self.kappa)

    def line(self) -> Any:  # Any: shapely LineString (untyped)
        """Return the line as a shapely geometry, e.g. for plotting or spatial joins.

        Returns:
            A shapely ``LineString`` through the samples, in map coordinates [m].
        """
        from shapely.geometry import LineString

        return LineString(np.column_stack([self.x, self.y]))

    def lane_layout(self, boundaries: pd.DataFrame, max_abs_d: float = 30.0) -> pd.DataFrame:
        """Project OpenDRIVE lane boundaries (``io.opendrive.lane_boundaries``) into this frame.

        Args:
            boundaries: Lane boundary points with ``road``, ``section``, ``lane``, ``side``, ``type``, ``width`` and
                the map coordinates ``x_/y_centre``, ``x_/y_inner``, ``x_/y_outer`` [m].
            max_abs_d: Points farther than this [m] from the line are dropped (as are points beyond its ends).

        Returns:
            Columns ``road``, ``section``, ``lane``, ``side``, ``type``, ``width`` [m], ``s_ref`` [m] and the lateral
            offsets ``d_centre``, ``d_inner``, ``d_outer`` [m]; the index of ``boundaries`` is kept.
        """
        b = boundaries
        s_c, d_c = self.project(b["x_centre"].to_numpy(), b["y_centre"].to_numpy())
        _, d_i = self.project(b["x_inner"].to_numpy(), b["y_inner"].to_numpy())
        _, d_o = self.project(b["x_outer"].to_numpy(), b["y_outer"].to_numpy())
        out = b[["road", "section", "lane", "side", "type", "width"]].assign(
            s_ref=s_c, d_centre=d_c, d_inner=d_i, d_outer=d_o
        )
        keep = (np.abs(d_c) <= max_abs_d) & (s_c >= self.s[0]) & (s_c <= self.s[-1])
        return out[keep]


def lateral_kinematics(t: npt.ArrayLike, d: npt.ArrayLike, smooth_s: float = 1.0) -> tuple[FloatArray, FloatArray]:
    """Return the lateral speed and acceleration from the Frenet offset (cubic Savitzky-Golay).

    Args:
        t: Sample times [s].
        d: Lateral offset [m].
        smooth_s: Window of the filter [s] (odd number of samples, at least 5).

    Returns:
        ``(v_lat, a_lat)`` [m/s], [m/s^2]; plain ``np.gradient`` derivatives if the track is not longer than the
        window.
    """
    from scipy.signal import savgol_filter

    t, d = np.asarray(t, dtype=float), np.asarray(d, dtype=float)
    dt = float(np.median(np.diff(t)))
    n = odd_window(smooth_s / dt)
    if len(d) <= n:
        return np.gradient(d, t), np.gradient(np.gradient(d, t), t)
    return savgol_filter(d, n, 3, deriv=1, delta=dt), savgol_filter(d, n, 3, deriv=2, delta=dt)
