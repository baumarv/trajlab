# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Diagnostic plots of pipeline outputs for visual checks of the tests (optional, needs matplotlib and seaborn)."""

from __future__ import annotations

import geopandas as gpd
from pathlib import Path

#: Repository root and the folder the plots are written to.
PROJECT_ROOT = Path(__file__).parent.parent
PLOT_DIR = PROJECT_ROOT / "tests" / "plots"


def generate_pipeline_test_plots(gdf_processed: gpd.GeoDataFrame, plot_dir: Path = PLOT_DIR) -> None:
    """Write diagnostic plots of a pipeline output.

    Inspects the available columns (``speed``, ``vel``, ``acceleration``, ``ax``, ``pos_lon``, ``pos_lat``,
    ``lane_fixed`` / ``lane``, ``is_changing_lane``, ``clearance_front``) and writes the plots it can:

    1. ``test_kinematics_profiles.png``: speed and acceleration of three vehicles;
    2. ``test_lane_changes_frenet.png``: lateral against longitudinal position with the lanes and lane changes;
    3. ``test_zoomed_kinematics.png``: speed, acceleration and lateral position of one vehicle;
    4. ``test_in_lane_clearances.png``: distribution and validity of the front clearance.

    Args:
        gdf_processed: Pipeline output.
        plot_dir: Output folder (created when missing).
    """
    # Plotting is an optional extra; import it only when plots are requested.
    import matplotlib.pyplot as plt
    import seaborn as sns

    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Kinematics Test Plot
    if "speed" in gdf_processed.columns and "pos_lon" in gdf_processed.columns:
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, dpi=120)

        vehs = gdf_processed["id"].value_counts().index[:3]
        for vid in vehs:
            sub = gdf_processed[gdf_processed["id"] == vid].sort_values("datum")
            t_sec = (sub["datum"] - sub["datum"].iloc[0]).dt.total_seconds()

            axes[0].plot(t_sec, sub["speed"], label=f"Vehicle {vid} (Smoothed)")
            if "vel" in sub.columns:
                axes[0].plot(
                    t_sec,
                    sub["vel"] * (3.6 if sub["vel"].max() < 60 else 1.0),
                    linestyle="--",
                    alpha=0.5,
                    label=f"Vehicle {vid} (Raw)",
                )

            acc_col = "acceleration" if "acceleration" in sub.columns else ("ax" if "ax" in sub.columns else None)
            if acc_col:
                axes[1].plot(t_sec, sub[acc_col], label=f"Vehicle {vid}")

        axes[0].set_title("Test Pipeline: Speed Profiles", fontweight="bold")
        axes[0].set_ylabel("Speed [km/h]")
        axes[0].grid(True)
        axes[0].legend()

        axes[1].set_title("Test Pipeline: Acceleration Profiles", fontweight="bold")
        axes[1].set_ylabel("Acceleration [m/s²]")
        axes[1].set_xlabel("Elapsed Time [s]")
        axes[1].grid(True)
        if acc_col:
            axes[1].legend()

        plt.tight_layout()
        plt.savefig(plot_dir / "test_kinematics_profiles.png", bbox_inches="tight")
        plt.close()

    # 2. Spatial Frenet & Multi-Subplot Lane Change Plot
    lane_col = (
        "lane_fixed" if "lane_fixed" in gdf_processed.columns else ("lane" if "lane" in gdf_processed.columns else None)
    )
    if lane_col and "pos_lon" in gdf_processed.columns and "pos_lat" in gdf_processed.columns:
        # Select up to 3 vehicles (preferring vehicles with active lane changes)
        if "is_changing_lane" in gdf_processed.columns and gdf_processed["is_changing_lane"].any():
            lc_vids = gdf_processed[gdf_processed["is_changing_lane"]]["id"].value_counts().index[:3].tolist()
        else:
            lc_vids = gdf_processed["id"].value_counts().index[:3].tolist()

        fig, axes = plt.subplots(len(lc_vids), 1, figsize=(14, 4 * len(lc_vids)), sharex=False, dpi=120)
        if len(lc_vids) == 1:
            axes = [axes]

        lane_colors = {0: "#0984e3", 1: "#00b894", 2: "#d63031"}

        for i, vid in enumerate(lc_vids):
            ax = axes[i]
            sub = gdf_processed[gdf_processed["id"] == vid].sort_values("datum").copy()

            # Scatter plot of spatial points
            for l_id in sorted(sub[lane_col].unique()):
                l_sub = sub[sub[lane_col] == l_id]
                c = lane_colors.get(int(l_id) % 3, "gray")
                ax.scatter(l_sub["pos_lon"], l_sub["pos_lat"], color=c, s=12, alpha=0.75, label=f"Lane {int(l_id)}")

            # Highlight active lane change regions
            if "is_changing_lane" in sub.columns and sub["is_changing_lane"].any():
                is_in_lc = False
                lc_start_x = None
                for idx in range(len(sub)):
                    row = sub.iloc[idx]
                    if row["is_changing_lane"] and not is_in_lc:
                        is_in_lc = True
                        lc_start_x = row["pos_lon"]
                    elif not row["is_changing_lane"] and is_in_lc:
                        is_in_lc = False
                        lc_end_x = row["pos_lon"]
                        ax.axvspan(lc_start_x, lc_end_x, color="#a29bfe", alpha=0.35)

            ax.set_title(f"Vehicle {vid} Spatial Trajectory & Lane Assignments", fontweight="bold")
            ax.set_ylabel("Lateral Position (pos_lat) [m]")
            ax.grid(True)
            ax.legend(loc="upper right", frameon=True)

            # Secondary Y-axis for step plot of assigned lane ID
            ax2 = ax.twinx()
            ax2.step(
                sub["pos_lon"], sub[lane_col], color="black", linestyle=":", linewidth=1.5, where="post", alpha=0.6
            )
            ax2.set_ylabel("Assigned Lane ID", color="black")

        axes[-1].set_xlabel("Longitudinal Distance (pos_lon) [m]")
        plt.suptitle("Test Pipeline: Multi-Subplot Spatial Trajectories & Lane Changes", fontweight="bold", y=0.99)
        plt.tight_layout()
        plt.savefig(plot_dir / "test_lane_changes_frenet.png", bbox_inches="tight")
        plt.close()

    # 3. Zoomed Kinematics & Micro-Continuity Plot
    if "speed" in gdf_processed.columns and "pos_lat" in gdf_processed.columns:
        vid_zoom = gdf_processed["id"].value_counts().index[0]
        sub_z = gdf_processed[gdf_processed["id"] == vid_zoom].sort_values("datum").copy()
        t_sec = (sub_z["datum"] - sub_z["datum"].iloc[0]).dt.total_seconds()

        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, dpi=120)

        # Subplot A: Speed
        axes[0].plot(t_sec, sub_z["speed"], color="#0984e3", linewidth=2.0, label="Speed (Smoothed)")
        if "vel" in sub_z.columns:
            axes[0].plot(
                t_sec,
                sub_z["vel"] * (3.6 if sub_z["vel"].max() < 60 else 1.0),
                color="#d63031",
                linestyle="--",
                linewidth=1.2,
                alpha=0.7,
                label="Speed (Raw)",
            )
        axes[0].set_title(f"A. Speed Profile ($v$) - Vehicle {vid_zoom}", fontweight="bold")
        axes[0].set_ylabel("Speed [km/h]")
        axes[0].grid(True)
        axes[0].legend(loc="upper right")

        # Subplot B: Acceleration
        acc_col = "acceleration" if "acceleration" in sub_z.columns else ("ax" if "ax" in sub_z.columns else None)
        if acc_col:
            axes[1].plot(t_sec, sub_z[acc_col], color="#6c5ce7", linewidth=1.8, label="Acceleration")
        axes[1].set_title("B. Acceleration Profile ($a_x$)", fontweight="bold")
        axes[1].set_ylabel("Acceleration [m/s²]")
        axes[1].grid(True)
        if acc_col:
            axes[1].legend(loc="upper right")

        # Subplot C: Lateral S-Curve
        axes[2].plot(t_sec, sub_z["pos_lat"], color="#00b894", linewidth=2.0, label="Lateral Position (pos_lat)")
        if "is_changing_lane" in sub_z.columns and sub_z["is_changing_lane"].any():
            is_in_lc = False
            t_start = None
            for idx in range(len(sub_z)):
                if sub_z["is_changing_lane"].iloc[idx] and not is_in_lc:
                    is_in_lc = True
                    t_start = t_sec.iloc[idx]
                elif not sub_z["is_changing_lane"].iloc[idx] and is_in_lc:
                    is_in_lc = False
                    t_end = t_sec.iloc[idx]
                    for ax_sub in axes:
                        ax_sub.axvspan(t_start, t_end, color="#a29bfe", alpha=0.25)

        axes[2].set_title("C. Micro-Continuity Lateral S-Curve ($y$) & Active Lane Changes", fontweight="bold")
        axes[2].set_ylabel("Lateral Position [m]")
        axes[2].set_xlabel("Elapsed Time [s]")
        axes[2].grid(True)
        axes[2].legend(loc="upper right")

        plt.suptitle(f"Test Pipeline: Zoomed Micro-Kinematics (Vehicle {vid_zoom})", fontweight="bold", y=0.99)
        plt.tight_layout()
        plt.savefig(plot_dir / "test_zoomed_kinematics.png", bbox_inches="tight")
        plt.close()

    # 4. In-Lane Clearance Plot
    if "clearance_front" in gdf_processed.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)

        valid_cl = gdf_processed["clearance_front"].dropna()
        sns.histplot(valid_cl.clip(-10, 150), bins=50, kde=True, ax=axes[0], color="#0984e3")
        axes[0].axvline(0.0, color="red", linestyle="--")
        axes[0].set_title("Test Pipeline: Clearance Front Distribution", fontweight="bold")
        axes[0].set_xlabel("Clearance Front [m]")
        axes[0].grid(True)

        pos_cnt = (valid_cl >= 0).sum()
        neg_cnt = (valid_cl < 0).sum()
        tot = pos_cnt + neg_cnt
        pct_pos = 100 * pos_cnt / tot if tot > 0 else 100

        axes[1].bar(["Valid (≥0m)", "Negative (<0m)"], [pos_cnt, neg_cnt], color=["#2ecc71", "#e74c3c"])
        axes[1].set_title(f"Clearance Validity (Valid: {pct_pos:.2f}%)", fontweight="bold")
        axes[1].set_ylabel("Point Count")
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(plot_dir / "test_in_lane_clearances.png", bbox_inches="tight")
        plt.close()
