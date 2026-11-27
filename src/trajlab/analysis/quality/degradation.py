# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Realistic degradation of clean ground-truth trajectories.

Provider-cleaned datasets such as exiD are smoother than raw drone
trajectories, so lane-assignment accuracy on them is an optimistic upper
bound. Their lane labels stay valid when measurement errors are added to the
positions (the true lane does not change), so degrading the positions with a
measured error model gives realistic test data with ground truth.

Error model (``ErrorModel``, parameters from a measured error-model JSON file
or from the configuration):

* **Autocorrelated noise**, longitudinal and lateral to the direction of
  travel, each an AR(1) process ``e_t = phi e_{t-1} + sqrt(1 - phi^2) sigma
  w_t`` with ``phi = exp(-dt / tau)`` (standard deviation ``sigma``,
  correlation time ``tau`` in seconds, so the result does not depend on the
  sampling rate).
* **Outlier bursts**: at ``outlier_rate_per_s`` per second of track, a burst
  of ``outlier_burst_s`` seconds in which the position jumps by
  ``outlier_amplitude_m`` along the direction of travel (random sign).
* **Fragmentation** (optional): gaps of ``gap_length_s`` at
  ``gaps_per_track_hour``; the samples inside are removed.
* **Perspective offset** (optional): HGVs are displaced laterally by
  ``kappa_hgv * (d - d_c)``, with ``d`` the lateral position
  relative to a reference line.

All random numbers come from ``numpy.random.default_rng(seed)``; the same
seed gives the same degraded data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from trajlab import conventions as C
from trajlab.analysis.quality.lane_metrics import class_group
from trajlab.typing import FloatArray, PathLike


@dataclass
class ErrorModel:
    """Parameters of the degradation (lengths in m, times in s).

    Attributes:
        sigma_lat_m: Standard deviation of the lateral AR(1) noise [m].
        tau_lat_s: Correlation time of the lateral noise [s].
        sigma_lon_m: Standard deviation of the longitudinal AR(1) noise [m].
        tau_lon_s: Correlation time of the longitudinal noise [s].
        outlier_rate_per_s: Outlier bursts per second of track [1/s].
        outlier_burst_s: Duration of one burst [s].
        outlier_amplitude_m: Longitudinal jump during a burst [m].
        gaps_per_track_hour: Fragmentation gaps per hour of track [1/h].
        gap_length_s: Duration of one gap [s].
        kappa_hgv: Perspective coefficient of the lateral HGV offset [-]; 0 disables it.
        d_c_m: Lateral position without perspective offset [m].
    """

    sigma_lat_m: float = 0.037
    tau_lat_s: float = 1.5
    sigma_lon_m: float = 0.37
    tau_lon_s: float = 25.8
    outlier_rate_per_s: float = 0.12
    outlier_burst_s: float = 0.25
    outlier_amplitude_m: float = 0.08
    gaps_per_track_hour: float = 0.0
    gap_length_s: float = 0.0
    kappa_hgv: float = 0.0
    d_c_m: float = 50.0

    @classmethod
    def from_json(cls, path: PathLike, perspective: bool = False, d_c_m: float | None = None) -> ErrorModel:
        """Build the model from a measured error-model JSON file.

        Args:
            path: The JSON file with ``sigma_*``, ``tau_*``, ``outliers``, ``outlier_burst_length_samples`` (10-Hz
                samples), ``outlier_amplitude_m`` and optionally the gap and ``perspective`` entries.
            perspective: Take ``kappa_hgv`` from the file (perspective offset); otherwise it stays 0.
            d_c_m: Lateral position without offset [m]; the class default when None.

        Returns:
            The model.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        bursts_per_s = np.mean([o["bursts_per_hour_of_track"] for o in data["outliers"].values()]) / 3600.0
        model = cls(
            sigma_lat_m=data["sigma_lat_m"],
            tau_lat_s=data["tau_lat_s"],
            sigma_lon_m=data["sigma_lon_m"],
            tau_lon_s=data["tau_lon_s"],
            outlier_rate_per_s=float(bursts_per_s),
            outlier_burst_s=0.1 * data["outlier_burst_length_samples"],
            outlier_amplitude_m=data["outlier_amplitude_m"],
            gaps_per_track_hour=data.get("gaps_per_track_hour", 0.0),
            gap_length_s=data.get("gap_length_median_s", 0.0),
        )
        if perspective and data.get("perspective", {}).get("kappa_hgv") is not None:
            model.kappa_hgv = float(data["perspective"]["kappa_hgv"])
            model.d_c_m = float(d_c_m if d_c_m is not None else model.d_c_m)
        return model

    def to_dict(self) -> dict[str, float]:
        """Return the parameters as a plain dict.

        Returns:
            Field name -> value, in the units of the attributes (e.g. for writing the model to JSON).
        """
        return asdict(self)


def ar1_noise(n: int, dt_s: float, sigma: float, tau_s: float, rng: np.random.Generator) -> FloatArray:
    """Draw stationary AR(1) noise with a given standard deviation and correlation time.

    Args:
        n: Number of samples.
        dt_s: Sampling interval [s].
        sigma: Standard deviation (unit of the result, here [m]).
        tau_s: Correlation time [s]; 0 or less gives white noise.
        rng: Random generator.

    Returns:
        The ``n`` noise values; zeros when ``n`` is 0 or ``sigma`` is not positive.
    """
    if n == 0 or sigma <= 0:
        return np.zeros(n)
    phi = float(np.exp(-dt_s / tau_s)) if tau_s > 0 else 0.0
    w = rng.normal(0.0, sigma * np.sqrt(1.0 - phi * phi), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + w[i]
    return out


def _directions(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute the direction of travel and its left normal per sample.

    Args:
        x: Planar x per sample of one track [m].
        y: Planar y per sample of one track [m].

    Returns:
        ``(tx, ty, nx, ny)``: components of the unit tangent and of the unit left normal [-].
    """
    tx, ty = np.gradient(x), np.gradient(y)
    norm = np.hypot(tx, ty)
    norm[norm == 0] = 1.0
    tx, ty = tx / norm, ty / norm
    return tx, ty, -ty, tx


def degrade(
    gdf: gpd.GeoDataFrame,
    model: ErrorModel,
    seed: int = 0,
    ref_line: LineString | None = None,
    fragmentation: bool = False,
    perspective: bool = False,
) -> gpd.GeoDataFrame:
    """Apply the error model to clean trajectories of one direction.

    Args:
        gdf: Planar trajectories (``RawFrame`` with ``attrs["coordinates"] == "planar"``): ``id``, ``datum``, point
            ``geometry`` (metric CRS) and ``class`` (for the perspective offset).
        model: Error parameters.
        seed: Random seed.
        ref_line: Reference line of the direction; needed for the perspective offset (lateral position ``d``).
        fragmentation: Remove the samples inside gaps.
        perspective: Displace HGVs laterally by ``kappa_hgv * (d - d_c)``.

    Returns:
        A copy sorted by ``id`` and ``datum`` with degraded ``geometry`` (and ``utm_x`` / ``utm_y`` if present)
        and without the samples inside gaps; other columns, including ground-truth labels, unchanged.
    """
    rng = np.random.default_rng(seed)
    out = gdf.sort_values([C.ID, C.TIME]).copy()
    x = out.geometry.x.to_numpy(dtype=float).copy()
    y = out.geometry.y.to_numpy(dtype=float).copy()
    keep = np.ones(len(out), dtype=bool)
    lat_shift = np.zeros(len(out))
    if perspective and model.kappa_hgv and ref_line is not None:
        from trajlab.processing.reference_line.projection import project_onto_centerline

        proj = project_onto_centerline(out[[C.ID, C.TIME, out.geometry.name]], ref_line)
        d = proj[C.POS_LAT].to_numpy(dtype=float)
        hgv = (
            (out[C.CLASS].map(class_group) == "hgv").to_numpy() if C.CLASS in out.columns else np.zeros(len(out), bool)
        )
        lat_shift[hgv] = model.kappa_hgv * (d[hgv] - model.d_c_m)
    for idx in out.groupby(C.ID).indices.values():
        n = len(idx)
        t = (out[C.TIME].iloc[idx] - out[C.TIME].iloc[idx[0]]).dt.total_seconds().to_numpy()
        dt = float(np.median(np.diff(t))) if n > 1 else 0.04
        tx, ty, nx, ny = _directions(x[idx], y[idx])
        e_lon = ar1_noise(n, dt, model.sigma_lon_m, model.tau_lon_s, rng)
        e_lat = ar1_noise(n, dt, model.sigma_lat_m, model.tau_lat_s, rng) + lat_shift[idx]
        duration = t[-1] if n > 1 else 0.0
        for _ in range(rng.poisson(model.outlier_rate_per_s * duration)):
            start = rng.uniform(0, max(duration - model.outlier_burst_s, 0))
            m = (t >= start) & (t < start + max(model.outlier_burst_s, dt))
            e_lon[m] += rng.choice([-1.0, 1.0]) * model.outlier_amplitude_m
        x[idx] += e_lon * tx + e_lat * nx
        y[idx] += e_lon * ty + e_lat * ny
        if fragmentation and model.gaps_per_track_hour > 0 and model.gap_length_s > 0:
            for _ in range(rng.poisson(model.gaps_per_track_hour * duration / 3600.0)):
                start = rng.uniform(0, max(duration - model.gap_length_s, 0))
                keep[idx[(t >= start) & (t < start + model.gap_length_s)]] = False
    out = out.set_geometry(gpd.points_from_xy(x, y), crs=gdf.crs)
    if C.UTM_X in out.columns:
        out[C.UTM_X], out[C.UTM_Y] = x, y
    return out[keep]


def summarise_noise(clean: gpd.GeoDataFrame, degraded: gpd.GeoDataFrame) -> dict[str, float]:
    """Summarise the displacement added by ``degrade`` (for tests and reports).

    Args:
        clean: The clean planar trajectories (``RawFrame``), row-aligned with ``degraded`` (sorted by ``id`` and
            ``datum``, no fragmentation).
        degraded: The degraded trajectories (``degrade``).

    Returns:
        ``sigma_x`` and ``sigma_y``: standard deviations of the displacement in x and y [m] (no lag-1 correlation).

    Raises:
        ValueError: If the rows are not aligned, i.e. the lengths or the ``id`` / ``datum`` values per row differ
            (e.g. ``clean`` not sorted, or samples removed by fragmentation).
    """
    if len(clean) != len(degraded):
        raise ValueError(f"clean and degraded are not row-aligned: {len(clean)} vs {len(degraded)} rows")
    for col in (C.ID, C.TIME):
        if not np.array_equal(clean[col].to_numpy(), degraded[col].to_numpy()):
            raise ValueError(f"clean and degraded are not row-aligned: column {col!r} differs (sort both by id, datum)")
    j = clean[[C.ID, C.TIME]].assign(dx=degraded.geometry.x.to_numpy() - clean.geometry.x.to_numpy(),
                                      dy=degraded.geometry.y.to_numpy() - clean.geometry.y.to_numpy())  # fmt: skip
    return {"sigma_x": float(j["dx"].std()), "sigma_y": float(j["dy"].std())}
