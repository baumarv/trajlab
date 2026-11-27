# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Estimate the lane geometry and label every sample with a lane (page 06 of the pipeline steps 01-10).

``estimate_lane_geometry`` is the entry function of the step: the rolling GMM lane tracker (``geometry``) labels the
samples, the labels are numbered from the right and the lane centers are summarized with their stability
diagnostics (``lane_geometry_diagnostics``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from trajlab import conventions as C
from trajlab.processing._common import require_columns
from trajlab.processing.lanes.geometry import collapse_and_standardize_lanes, estimate_lanes_rolling_tracker
from trajlab.processing.reference_line.projection import check_pos_lon_increasing
from trajlab.road_layout import LaneLayout
from trajlab.typing import TrackFrame


@dataclass(frozen=True)
class LaneGeometryParams:
    """Parameters of ``estimate_lane_geometry``; defaults of the preset ``drone_hgv_paper``.

    Attributes:
        lon_step_m: Step of the rolling window along ``pos_lon`` [m]. Defaults to 50.0.
        window_size_m: Length of the rolling window [m]. Defaults to 200.0.
        max_drift_m: Largest lateral drift [m] of a tracked lane center between two windows. Defaults to 2.0.
        gmm_model: ``"restricted"`` (equal lane widths, Chen & Krumm 2010) or ``"free"``. Defaults to
            ``"restricted"``.
        gmm_prior_eta_m: Prior lane width [m] of the restricted GMM. Defaults to 3.75.
        gmm_prior_kappa: Prior strength of the lane width. Defaults to 100.0.
        gmm_prior_nu: Prior degrees of freedom of the lane variance. Defaults to 3.0.
        gmm_prior_varsigma2_m2: Prior lane variance [m^2]. Defaults to 0.25.
        direction_consistency_min: Minimum share (0-1) of vehicles whose ``pos_lon`` increases. Defaults to 0.9.
    """

    lon_step_m: float = 50.0
    window_size_m: float = 200.0
    max_drift_m: float = 2.0
    gmm_model: str = "restricted"
    gmm_prior_eta_m: float = 3.75
    gmm_prior_kappa: float = 100.0
    gmm_prior_nu: float = 3.0
    gmm_prior_varsigma2_m2: float = 0.25
    direction_consistency_min: float = 0.9

    def priors(self) -> dict[str, float]:
        """Return the GMM priors as the tracker takes them.

        Returns:
            ``eta``, ``kappa``, ``nu`` and ``varsigma2``.
        """
        return {
            "eta": self.gmm_prior_eta_m,
            "kappa": self.gmm_prior_kappa,
            "nu": self.gmm_prior_nu,
            "varsigma2": self.gmm_prior_varsigma2_m2,
        }


@dataclass(frozen=True, eq=False)
class LaneGeometryResult:
    """Result of ``estimate_lane_geometry``.

    Attributes:
        tracks: The samples with ``lane``.
        centers: Lane centers per window (``km_bin``, ``lane``, ``center_y`` [m]), lanes numbered like ``lane``;
            empty if no sample was labeled.
        diagnostics: Stability of the geometry (``lane_geometry_diagnostics``); None if no sample was labeled.
    """

    tracks: TrackFrame
    centers: pd.DataFrame
    diagnostics: dict[str, Any] | None  # Any: counts, shares and a per-lane dict


def estimate_lane_geometry(
    tracks: TrackFrame, *, params: LaneGeometryParams | None = None, layout: LaneLayout | None = None
) -> LaneGeometryResult:
    """Track the lanes with a rolling GMM along the road and label every sample with its lane.

    Entry function of page 06 of the pipeline steps 01-10 (``docs/pipeline/06_lane_geometry.md``). Requires the
    columns ``id``, ``datum``, ``pos_lon`` and ``pos_lat`` [m] (``project_to_reference_line``, best after
    ``align_lateral_positions``) and adds ``lane`` (0 auxiliary lane, 1 rightmost main lane, -1 not assigned).
    Method: Gaussian mixtures in rolling windows along ``pos_lon``, restricted to equal lane widths after Chen &
    Krumm (2010), lane centers tracked from window to window.

    Example:
        >>> import trajlab
        >>> from trajlab.processing.lanes import estimate_lane_geometry
        >>> from trajlab.processing.reference_line import project_to_reference_line
        >>> from trajlab.road_layout import LaneLayout
        >>> raw = trajlab.examples.synthetic_motorway()
        >>> ref_east, _ = trajlab.estimate_ref_lines(raw)
        >>> tracks = project_to_reference_line(raw[raw["orientation"] > 0], ref_east)
        >>> labeled = estimate_lane_geometry(tracks, layout=LaneLayout(n_main_lanes=3)).tracks

    Args:
        tracks: Samples of one direction of travel. Not modified.
        params: Parameters; None uses ``LaneGeometryParams()``.
        layout: Number of main lanes and the zones of the site; None uses ``LaneLayout()`` (3 lanes, no zones).

    Returns:
        The labeled samples, the lane centers and the diagnostics.
    """
    params = params or LaneGeometryParams()
    layout = layout or LaneLayout()
    require_columns(tracks, (C.ID, C.TIME, C.POS_LON, C.POS_LAT), "estimate_lane_geometry")
    check_pos_lon_increasing(tracks, "estimate_lane_geometry", params.direction_consistency_min)
    # 1. rolling GMM lane tracking
    df_labeled, _, centers = estimate_lanes_rolling_tracker(
        tracks,
        lon_step=params.lon_step_m,
        window_size=params.window_size_m,
        max_lanes=layout.n_main_lanes,
        max_drift=params.max_drift_m,
        lane_count_zones=layout.lane_count_zones,  # type: ignore[arg-type]  # a list after LaneLayout.__post_init__
        aux_lane_zones=layout.auxiliary_lane_zones,
        gmm_model=params.gmm_model,  # type: ignore[arg-type]  # "free" or "restricted"
        gmm_priors=params.priors(),
    )
    if df_labeled.empty:
        out = tracks.copy()
        out[C.LANE] = C.UNASSIGNED_LANE
        return LaneGeometryResult(tracks=out, centers=pd.DataFrame(), diagnostics=None)
    # 2. lanes numbered from the right
    standardised = collapse_and_standardize_lanes(df_labeled, max_lanes=layout.max_main_lanes())
    # 3. lane centers in the standardized numbering, stability diagnostics
    std_centers = _standardised_centers(df_labeled[C.LANE], standardised[C.LANE], centers)
    diagnostics = lane_geometry_diagnostics(centers.attrs.get("windows", pd.DataFrame()), std_centers, params.gmm_model)
    return LaneGeometryResult(tracks=standardised, centers=std_centers, diagnostics=diagnostics)


def lane_geometry_diagnostics(
    windows: pd.DataFrame, centers: pd.DataFrame, gmm_model: str
) -> dict[str, Any]:  # Any: counts, shares and a per-lane dict
    """Summarise the stability of the Step 4 geometry: lost-lane windows and the spread of each lane centre along s.

    Args:
        windows: Per-window records of the tracker (``attrs["windows"]`` of its centre table).
        centers: Standardised lane centres (``km_bin``, ``lane``, ``center_y`` [m]).
        gmm_model: The GMM model used (``"free"`` or ``"restricted"``), recorded as is.

    Returns:
        A dict with ``gmm_model``, ``windows`` and, if available, ``windows_lane_lost``, ``windows_lane_lost_share``
        (share of the windows with tracked lanes in which a tracked lane got no centre of the window fit) and
        ``centre_sd_m`` (per standardised lane, the standard deviation [m] of its centre over the windows; on a
        road of constant cross-section after alignment ideally ~0).
    """
    out = {"gmm_model": gmm_model, "windows": int(len(windows))}
    if len(windows):
        tracked = windows[windows["n_tracked"] > 0]
        out["windows_lane_lost"] = int(tracked["lane_lost"].sum())
        out["windows_lane_lost_share"] = float(tracked["lane_lost"].mean()) if len(tracked) else 0.0
    if len(centers) and C.LANE in centers.columns:
        main = centers[centers[C.LANE] >= C.FIRST_MAIN_LANE]
        out["centre_sd_m"] = {int(k): float(v) for k, v in main.groupby(C.LANE)["center_y"].std().items()}  # type: ignore[call-overload]  # pandas-stubs: key
    return out


def _standardised_centers(raw_labels: pd.Series, std_labels: pd.Series, centers: pd.DataFrame) -> pd.DataFrame:
    """Map the tracker centres from raw tracking IDs to the standardised lane numbers (mean if collapsed)."""
    if centers.empty:
        return centers
    pairs = pd.DataFrame({"raw": raw_labels.to_numpy(), "std": std_labels.to_numpy()})
    pairs = pairs[pairs["raw"] >= C.FIRST_MAIN_LANE]
    mapping = pairs.groupby("raw")["std"].agg(lambda x: x.mode().iloc[0]).to_dict()
    out = centers.assign(**{C.LANE: centers[C.LANE].map(mapping)}).dropna(subset=[C.LANE])
    out[C.LANE] = out[C.LANE].astype(int)
    return out.groupby(["km_bin", C.LANE], as_index=False)["center_y"].mean()  # type: ignore[return-value]  # as_index=False gives a DataFrame


__all__ = ["LaneGeometryParams", "LaneGeometryResult", "estimate_lane_geometry", "lane_geometry_diagnostics"]
