# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Draw the small figures of the README start page, one per processing step, into ``docs/assets/readme/``.

Each figure calls the public entry functions of the steps without a configuration object, as in
``docs/single_steps.md``. Data: the synthetic motorway of ``trajlab.examples`` (the truth is known, so a figure can
show before, after and truth) and, where real data carry the message, a small cut of NGSIM I-80
(``TRAJLAB_NGSIM_DIR``). Without NGSIM the two NGSIM figures are drawn from the synthetic data. Fixed seeds; about
40 s.

Usage (from the repository root)::

    python docs/scripts/make_readme_figures.py [--ngsim-dir DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import trajlab  # noqa: E402
from trajlab import conventions as C  # noqa: E402
from trajlab import env  # noqa: E402
from trajlab.examples import LANE_WIDTH, ORIGIN, synthetic_motorway_with_truth  # noqa: E402
from trajlab.processing.alignment import align_lateral_positions  # noqa: E402
from trajlab.processing.kinematics import reconstruct_kinematics  # noqa: E402
from trajlab.processing.lanes import assign_lanes, estimate_lane_geometry  # noqa: E402
from trajlab.processing.perspective import PerspectiveParams, correct_perspective  # noqa: E402
from trajlab.processing.reference_line import project_to_reference_line  # noqa: E402
from trajlab.processing.stitching import stitch_fragments  # noqa: E402
from trajlab.road_layout import AuxLaneZone, LaneLayout  # noqa: E402
from trajlab.visualization import style  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "assets" / "readme"
#: Figure size [in]: half the print width (234 pt), so that the 7 pt text of the style reads as in print when the
#: README shows the figure 400 px wide; resolution [dpi] for a PNG 800 px wide.
SIZE_IN = style.figure_size_in(0.5)
DPI = 800 / SIZE_IN[0]
#: Line style of the two vehicle classes (style.LINESTYLE).
CAR_LS, HGV_LS = style.LINESTYLE["car"], style.LINESTYLE["hgv"]
#: Seed and length [s] of the synthetic recording; HGV offsets per camera view [m] (the defaults of the example).
SEED, DURATION_S, HGV_OFFSETS_M = 0, 60.0, (0.4, 1.5)
#: Radius [m] of the synthetic road in the projection figure: curved enough to be seen, below the 60-70 degree
#: turn up to which the reference line is estimated from the data (docs/pipeline/01_reference_line_projection.md).
CURVED_RADIUS_M = 1500.0
#: Synthetic road layout: three main lanes per direction, no auxiliary lane.
SYNTHETIC_LAYOUT = LaneLayout(n_main_lanes=3)
#: Bin length [m] of the HGV-minus-car offset, as the estimator of docs/method.md (perspective correction).
OFFSET_BIN_M = 50.0
#: NGSIM I-80 file and the number of vehicles of each cut (the first vehicles to enter; keeps the run short).
NGSIM_FILE = Path("i-80") / "data" / "0400pm-0415pm" / "trajectories-0400-0415.txt"
NGSIM_KINEMATICS_VEHICLES, NGSIM_GEOMETRY_VEHICLES = 30, 120
#: Position noise [m] of the synthetic stand-in for the NGSIM kinematics figure.
NOISY_STD_M = 0.3
#: Display range of the acceleration [m/s^2]; raw finite differences beyond it are clipped.
ACC_LIMIT = 6.0
#: Duration [s] of a synthetic lane change: a cosine profile over 5 s whose midpoint is the true line crossing
#: (``trajlab.examples.synthetic_motorway_with_truth``).
SYNTHETIC_LC_DURATION_S = 5.0


@dataclass(frozen=True)
class SyntheticChain:
    """The eastbound synthetic samples after each step that a figure shows.

    Attributes:
        projected: After step 01 (``project_to_reference_line``).
        corrected: After step 02 (``correct_perspective``).
        stitched: After steps 03 and 04 (``align_lateral_positions``, ``stitch_fragments`` with bridged joints).
        links: Link records of the stitching.
        lanes: After steps 05-09 (``reconstruct_kinematics``, ``estimate_lane_geometry``, ``assign_lanes``).
        events: Event table of ``assign_lanes``.
        truth: True lane per sample (``synthetic_motorway_with_truth``).
        hand_over: Position of the camera hand-over [m].
    """

    projected: pd.DataFrame
    corrected: pd.DataFrame
    stitched: pd.DataFrame
    links: pd.DataFrame
    lanes: pd.DataFrame
    events: pd.DataFrame
    truth: pd.DataFrame
    hand_over: float


def main() -> int:
    """Draw all README figures.

    Returns:
        0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ngsim-dir", default=env.get("TRAJLAB_NGSIM_DIR"), help="NGSIM root (TRAJLAB_NGSIM_DIR)")
    parser.add_argument("--out", default=str(OUT), help="output folder")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(style.matplotlib_rc())
    chain = run_synthetic_chain()
    ngsim = _read_ngsim(args.ngsim_dir)
    figures = {
        "projection": plot_projection(),
        "perspective": plot_perspective(chain),
        "stitching": plot_stitching(chain),
        "kinematics": plot_kinematics(ngsim if ngsim is not None else _noisy_synthetic()),
        "lane_geometry": plot_lane_geometry(ngsim if ngsim is not None else chain.stitched),
        "lane_change": plot_lane_change(chain),
    }
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.png", dpi=DPI, metadata={"Software": None})  # no tool or path in the PNG
        plt.close(fig)
    print(f"{len(figures)} figures in {out} ({'NGSIM and synthetic' if ngsim is not None else 'synthetic only'})")
    return 0


def run_synthetic_chain() -> SyntheticChain:
    """Run the entry functions of steps 01-09 on the eastbound direction of the synthetic motorway.

    Returns:
        The samples after each step that a figure shows.
    """
    raw, truth = synthetic_motorway_with_truth(duration_s=DURATION_S, hgv_offsets_m=HGV_OFFSETS_M, seed=SEED)
    ref, _ = trajlab.estimate_ref_lines(raw)
    projected = project_to_reference_line(raw[raw[C.ORIENTATION] > 0], ref)  # 01
    corrected = correct_perspective(projected, params=PerspectiveParams(correction="class_offset_empirical_view"))
    aligned = align_lateral_positions(corrected.tracks, layout=SYNTHETIC_LAYOUT).tracks  # 03
    stitched = stitch_fragments(aligned, bridge_joints=True)  # 04
    kinematics = reconstruct_kinematics(stitched.tracks)  # 05
    geometry = estimate_lane_geometry(kinematics.tracks, layout=SYNTHETIC_LAYOUT)  # 06
    lanes = assign_lanes(  # 07-09
        geometry.tracks, layout=SYNTHETIC_LAYOUT, lane_centers=geometry.centers, road_length_m=ref.length
    )
    return SyntheticChain(projected=projected, corrected=corrected.tracks, stitched=stitched.tracks,
                          links=stitched.links, lanes=lanes.tracks, events=lanes.events, truth=truth,
                          hand_over=raw.attrs["hand_over_s"])  # fmt: skip


# --- figures ----------------------------------------------------------------------------------------------------


def plot_projection() -> plt.Figure:
    """Step 01: vehicles on a curved road in map coordinates x/y and in road coordinates s/d (after step 03).

    The HGVs carry no perspective offset here, so that the figure shows only the projection.
    """
    raw = trajlab.examples.synthetic_motorway(
        duration_s=DURATION_S, radius_m=CURVED_RADIUS_M, hgv_offsets_m=(0.0, 0.0), seed=SEED
    )
    ref, _ = trajlab.estimate_ref_lines(raw)
    tracks = project_to_reference_line(raw[raw[C.ORIENTATION] > 0], ref)
    tracks = align_lateral_positions(tracks, layout=SYNTHETIC_LAYOUT).tracks
    sample = _longest_tracks(tracks, 9)
    fig, (ax_xy, ax_sd) = plt.subplots(1, 2, figsize=SIZE_IN, layout="constrained", width_ratios=(1.0, 1.5))
    for _, g in sample.groupby(C.ID):
        color, ls = (style.HGV, HGV_LS) if g[C.CLASS].iloc[0] == "Heavy Vehicle" else (style.CAR, CAR_LS)
        ax_xy.plot(g["utm_x"] - ORIGIN[0], g["utm_y"] - ORIGIN[1], color=color, ls=ls, lw=0.8)
        ax_sd.plot(g[C.POS_LON], g[C.POS_LAT], color=color, ls=ls, lw=0.8)
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set(xlabel="x [m]", ylabel="y [m]")
    ax_xy.set_title("map", loc="left")
    ax_sd.set(xlabel="s along the road [m]", ylabel="d lateral [m]")
    ax_sd.set_title("road", loc="left")
    ax_sd.plot([], [], color=style.CAR, ls=CAR_LS, lw=0.8, label="car")
    ax_sd.plot([], [], color=style.HGV, ls=HGV_LS, lw=0.8, label="HGV")
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def plot_perspective(chain: SyntheticChain) -> plt.Figure:
    """Step 02: the lateral HGV-minus-car offset in lane 1 along the road, before and after the correction."""
    before, after = _hgv_offset(chain.projected, chain.truth), _hgv_offset(chain.corrected, chain.truth)
    sign = np.sign(before.median())  # sign of d relative to the built-in offset (left normal of the road)
    built_in = sign * np.where(before.index < chain.hand_over, HGV_OFFSETS_M[0], HGV_OFFSETS_M[1])
    fig, ax = plt.subplots(figsize=SIZE_IN, layout="constrained")
    ax.step(before.index, built_in, where="mid", color=style.REFERENCE, lw=2.0, label="built-in offset (truth)")
    ax.plot(before.index, before, color=style.HGV, ls=HGV_LS, marker="o", ms=2.5, label="before correction")
    ax.plot(after.index, after, color=style.ESTIMATE, marker="s", ms=2.5, lw=1.4, label="after correction")
    ax.axvline(chain.hand_over, color=style.ACCENT, ls="--", lw=0.8)
    ax.annotate("camera hand-over", (chain.hand_over, 0.75), xytext=(6, 0), textcoords="offset points")
    ax.set(xlabel="s along the road [m]", ylabel="HGV − car offset, lane 1 [m]")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False)
    return fig


def _hgv_offset(tracks: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """Return the median lateral HGV-minus-car offset [m] in the true lane 1 per bin of ``s`` [m]."""
    lane1 = tracks.merge(truth[[C.ID, C.TIME, C.LANE]], on=[C.ID, C.TIME])
    lane1 = lane1[lane1[C.LANE] == 1].assign(bin=lambda d: (d[C.POS_LON] // OFFSET_BIN_M + 0.5) * OFFSET_BIN_M)
    median = lane1.groupby(["bin", C.CLASS])[C.POS_LAT].median().unstack()
    return (median["Heavy Vehicle"] - median["Car"]).dropna()


def plot_stitching(chain: SyntheticChain) -> plt.Figure:
    """Step 04: fragments cut at the camera hand-over and the joints that stitching bridges between them."""
    t0 = chain.projected[C.TIME].min()
    fig, ax = plt.subplots(figsize=SIZE_IN, layout="constrained")
    for tail, head in chain.links.loc[chain.links["linked"], ["tail", "head"]].itertuples(index=False):
        for fragment, ls in ((tail, "-"), (head, ":")):
            g = chain.projected[chain.projected[C.ID] == fragment]
            ax.plot(_seconds(g, t0), g[C.POS_LON], color=style.SECONDARY, ls=ls, lw=1.2)
        vehicle = chain.stitched.loc[chain.stitched["fragment_id"] == head, C.ID].iloc[0]
        bridge = chain.stitched[(chain.stitched[C.ID] == vehicle) & chain.stitched["is_bridge"]]
        ax.plot(_seconds(bridge, t0), bridge[C.POS_LON], color=style.ESTIMATE, lw=2.2)
    ax.axhline(chain.hand_over, color=style.ACCENT, ls="--", lw=0.8)
    ax.set_ylim(chain.hand_over - 100.0, chain.hand_over + 100.0)
    ax.set_xlim(*_time_window(chain, t0, ax.get_ylim()))
    ax.annotate("camera hand-over", (ax.get_xlim()[1], chain.hand_over), xytext=(-4, 3), textcoords="offset points",
                ha="right")  # fmt: skip
    ax.plot([], [], color=style.SECONDARY, lw=1.2, label="fragment before the gap")
    ax.plot([], [], color=style.SECONDARY, ls=":", lw=1.2, label="fragment after the gap")
    ax.plot([], [], color=style.ESTIMATE, lw=2.2, label="joint bridged by stitching")
    ax.set(xlabel="time [s]", ylabel="s along the road [m]")
    ax.legend(loc="upper left", frameon=False)
    return fig


def plot_kinematics(tracks: pd.DataFrame) -> plt.Figure:
    """Step 05: speed and acceleration of one vehicle, raw finite differences and Montanino & Punzo."""
    cut = _first_vehicles(tracks, NGSIM_KINEMATICS_VEHICLES)
    rec = reconstruct_kinematics(cut).tracks
    vid = rec.groupby(C.ID)[C.ACCELERATION].apply(lambda a: a.max() - a.min()).idxmax()
    raw = cut[cut[C.ID] == vid].sort_values(C.TIME)
    smooth = rec[rec[C.ID] == vid].sort_values(C.TIME)
    t0 = raw[C.TIME].min()
    t_raw = _seconds(raw, t0)
    dt = float(np.median(np.diff(t_raw)))
    v_raw = np.gradient(raw[C.POS_LON].to_numpy(), dt)  # central differences of the position
    a_raw = np.gradient(v_raw, dt)
    fig, (ax_v, ax_a) = plt.subplots(2, 1, figsize=SIZE_IN, sharex=True, layout="constrained")
    ax_v.plot(t_raw, v_raw * 3.6, color=style.REFERENCE, lw=0.5, label="from raw positions")
    ax_v.plot(_seconds(smooth, t0), smooth[C.SPEED], color=style.ESTIMATE, lw=1.4, label="reconstructed")
    ax_a.plot(t_raw, np.clip(a_raw, -ACC_LIMIT, ACC_LIMIT), color=style.REFERENCE, lw=0.5)
    ax_a.plot(_seconds(smooth, t0), smooth[C.ACCELERATION], color=style.ESTIMATE, lw=1.4)
    ax_v.set(ylabel="v [km/h]")
    ax_a.set(xlabel="time [s]", ylabel="a [m/s²]", ylim=(-ACC_LIMIT, ACC_LIMIT))
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def plot_lane_geometry(tracks: pd.DataFrame) -> plt.Figure:
    """Step 06: where the vehicles drive and the lane centers estimated from it, per bin along the road."""
    zones = [AuxLaneZone(**z) for z in tracks.attrs.get("auxiliary_lane_zones", [])]
    layout = LaneLayout(n_main_lanes=tracks.attrs.get("n_lanes", 3), auxiliary_lane_zones=zones)
    cut = _first_vehicles(tracks, NGSIM_GEOMETRY_VEHICLES)
    centers = estimate_lane_geometry(cut, layout=layout).centers
    fig, ax = plt.subplots(figsize=SIZE_IN, layout="constrained")
    density = LinearSegmentedColormap.from_list("density", ["white", style.LANE_CENTRE, style.TEXT])
    ax.grid(False)
    ax.hist2d(cut[C.POS_LON], cut[C.POS_LAT], bins=(110, 140), cmap=density, cmin=1, vmax=25, rasterized=True)
    for zone in layout.auxiliary_lane_zones:
        ax.axvspan(zone.lon_start, zone.lon_end, color=style.ACCENT, alpha=0.12, lw=0)
    for lane, g in centers.groupby(C.LANE):
        ax.plot(g["km_bin"], g["center_y"], color=style.ESTIMATE, lw=1.2, marker="o", ms=1.5)
        ax.annotate(f"{lane}", (g["km_bin"].max(), g["center_y"].iloc[-1]), xytext=(3, 0), textcoords="offset points",
                    va="center", color=style.ESTIMATE)  # fmt: skip
    ax.plot([], [], color=style.ESTIMATE, lw=1.2, marker="o", ms=1.5, label="estimated lane center")
    if layout.auxiliary_lane_zones:
        ax.fill_between([], [], color=style.ACCENT, alpha=0.12, label="on-ramp (configured)")
    ax.set(xlabel="s along the road [m]", ylabel="d lateral [m]")
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def plot_lane_change(chain: SyntheticChain) -> plt.Figure:
    """Step 07: the lateral position of a vehicle during a lane change, the detected and the true window."""
    events = chain.events
    change = events[(events["event_type"] == "lane_change") & events["lane_start"].notna()].iloc[0]
    true_t = _true_crossing(chain.truth, change[C.ID])
    fig, ax = plt.subplots(figsize=SIZE_IN, layout="constrained")
    window = (_rel(change["time_start"], true_t), _rel(change["time_end"], true_t))
    ax.axvspan(*window, color=style.ACCENT, alpha=0.15, lw=0, label="detected lane change")
    half = SYNTHETIC_LC_DURATION_S / 2
    ax.errorbar(0.0, LANE_WIDTH + 0.6, xerr=half, color=style.REFERENCE, capsize=3, lw=1.6, label="true lane change")
    ax.axvline(0.0, color=style.REFERENCE, ls=":", lw=0.8)
    d = _lateral_from_start(chain.lanes, change[C.ID], change["time_start"], true_t)
    ax.plot(d.index, d, color=style.CAR, ls=CAR_LS, lw=1.4, label="lateral position (car)")
    ax.axhline(LANE_WIDTH / 2, color=style.LANE_CENTRE, ls="--", lw=0.8)
    ax.annotate("lane line", (-9.8, LANE_WIDTH / 2), xytext=(0, 2), textcoords="offset points", color=style.SECONDARY)
    ax.set(xlim=(-10, 10), ylim=(-0.5, LANE_WIDTH + 1.2))
    ax.set(xlabel="time from the true line crossing [s]", ylabel="d from the start lane [m]")
    ax.legend(loc="upper left", frameon=False)
    return fig


def _lateral_from_start(tracks: pd.DataFrame, vid: int, t_start: pd.Timestamp, t_event: pd.Timestamp) -> pd.Series:
    """Return ``pos_lat`` [m] of one vehicle relative to its position before ``t_start``, by seconds from ``t_event``.

    The sign is chosen so that the lane change points upwards.
    """
    g = tracks[tracks[C.ID] == vid].sort_values(C.TIME)
    t = (g[C.TIME] - pd.Timestamp(t_event)).dt.total_seconds().to_numpy()
    d = g[C.POS_LAT].to_numpy()
    d = d - np.median(d[(g[C.TIME] < pd.Timestamp(t_start)).to_numpy()])
    return pd.Series(np.sign(d[-1]) * d, index=t)


def _true_crossing(truth: pd.DataFrame, vid: int) -> pd.Timestamp:
    """Return the time at which the true lane of a vehicle changes (the line crossing)."""
    g = truth[truth[C.ID] == vid].sort_values(C.TIME)
    return g.loc[g[C.LANE].diff().fillna(0) != 0, C.TIME].iloc[0]


def _time_window(chain: SyntheticChain, t0: pd.Timestamp, s_range: tuple[float, float]) -> tuple[float, float]:
    """Return the time range [s from ``t0``] in which the linked fragments are inside ``s_range`` [m]."""
    ids = set(chain.links.loc[chain.links["linked"], ["tail", "head"]].to_numpy().ravel())
    g = chain.projected[chain.projected[C.ID].isin(ids) & chain.projected[C.POS_LON].between(*s_range)]
    t = _seconds(g, t0)
    return float(t.min()) - 0.5, float(t.max()) + 0.5


# --- data and helpers -------------------------------------------------------------------------------------------


def _read_ngsim(root: str | None) -> pd.DataFrame | None:
    """Read NGSIM I-80 4:00-4:15 pm, or return None if the file is not there."""
    path = Path(root) / NGSIM_FILE if root else None
    if path is None or not path.exists():
        print("NGSIM not found (TRAJLAB_NGSIM_DIR): the kinematics and lane-geometry figures use synthetic data")
        return None
    return trajlab.read_dataset("ngsim", path)


def _noisy_synthetic() -> pd.DataFrame:
    """Return the projected eastbound synthetic vehicles with the position noise of a video detection."""
    raw = trajlab.examples.synthetic_motorway(duration_s=DURATION_S, noise_std_m=NOISY_STD_M, seed=SEED)
    ref, _ = trajlab.estimate_ref_lines(raw)
    return project_to_reference_line(raw[raw[C.ORIENTATION] > 0], ref)


def _first_vehicles(tracks: pd.DataFrame, n: int) -> pd.DataFrame:
    """Return the samples of the ``n`` vehicles that enter first."""
    first = tracks.groupby(C.ID)[C.TIME].min().sort_values()
    return tracks[tracks[C.ID].isin(first.index[:n])]


def _longest_tracks(tracks: pd.DataFrame, n: int) -> pd.DataFrame:
    """Return the samples of the ``n`` vehicles with the longest observed road length."""
    extent = tracks.groupby(C.ID)[C.POS_LON].agg(lambda s: s.max() - s.min()).sort_values()
    return tracks[tracks[C.ID].isin(extent.index[-n:])]


def _seconds(g: pd.DataFrame, t0: pd.Timestamp) -> np.ndarray:
    """Return the timestamps of ``g`` in seconds from ``t0``."""
    return (g[C.TIME] - t0).dt.total_seconds().to_numpy()


def _rel(t: pd.Timestamp, t0: pd.Timestamp) -> float:
    """Return ``t - t0`` in seconds."""
    return (pd.Timestamp(t) - pd.Timestamp(t0)).total_seconds()


if __name__ == "__main__":
    raise SystemExit(main())
