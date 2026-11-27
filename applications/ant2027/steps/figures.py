# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Figures 1 and 2 of the ANT 2027 paper in the Procedia style (``plot_style.py``), variants A and B.

Figure 1 (method), Site 1, campaign 1b, site1b_r05 dir1 (two camera hand-overs, three views):

(a) s–d density of the HGV positions without correction and with the per-view offset (cache of ``assignment_runs.py``, settings
    ``nocorr`` / ``view``; the robust reading changes no view on our data), car lane centres (cars, V3 labels, 25 m bins, running
    median over 5 bins), view boundaries dotted with "view 1/2/3", δ_v per view;
(b) d(t) of HGV 1274 (t = 35–75 s of its track): lane centres at the vehicle's position (solid), lane boundaries as
    midpoints of the centres (dashed), detected lane change shaded, lateral excursion as a bracket; two label strips:
    point-wise GMM (``lane_L2``, per-view offset) and HMM V3 (``lane_fixed``, processing chain). The case shows a real
    lane change 1 → 2 (both) and a 1.4 s point-wise return to lane 1 near the boundary that the HMM does not follow.

Figure 2 (results):

(a) time–space diagram of lane 2 of site1b_r05 dir1 (vehicles that use lane 2: whole trajectory light grey, lane-2 part in the
    class style), t = 780–930 s (dense, 75–85 km/h, HGV share ≈ 0.4): left the point-wise
    GMM without correction, right HMM V3 with the per-view offset; robust in-lane overtakings (as Table 2: caches of
    ``assignment_runs.py`` / ``hmm_variant_runs.py``, exclusions) as red crosses. Lane 2 rather than lane 1: without correction the dir1 HGVs of lane 1
    are labelled lane 2 (positive offset), so the overtakings arise in lane 2 (682 of 706 in this direction);
(b) ECDF of the lane-change durations (processing chain, exclusions): cars (all campaigns), HGVs campaign 1b, highD cars
    (grey, 201 quantiles of ``highd_summary.json``); no 3 s filter line.

The paper compares no accelerations: the former panel (c) (acceleration densities against highD) is gone; the kinematics
reconstruction stays part of the processing chain.

Variant A: Figure 1 = (a, b); Figure 2 = (a, b) at 468 x 190 pt, (a) about two thirds of the width. Variant B: Figure 1
also carries Figure 2(a) (second row), Figure 2 keeps (b) alone (half the text width). "medium vehicles" enter the legend of
Figure 2 only if panel (a) draws one. Writes ``<out>/figures/paper/variants/fig{1,2}_{A,B}.{pdf,png}`` and
``<out>/results/figure_numbers.md`` (window, counts, n and medians behind the curves).
"""

# ruff: noqa: E501
import argparse
import json
import os
from trajlab import env as tl_env
import warnings

os.environ.setdefault("ANT_CHAIN", "view")
os.environ.setdefault("ANT_CHAIN_EXCLUDE", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

import plot_style as P  # noqa: E402
from common import CACHE_ROOT, FIGURES, RESULTS  # noqa: E402
from recordings import CAMPAIGN_LABELS  # noqa: E402

RUNS = CACHE_ROOT / "p10"
HMM_RUNS = CACHE_ROOT / "p16" / "ours"
CHAIN = CACHE_ROOT / "p9_view"
LOCAL = CACHE_ROOT / "p17"
OUT = FIGURES / "paper" / "variants"
TAG, REC, EX_ID, EX_T = "site1b_r05_pos", "site1b_r05_pos", 1274, (35.0, 75.0)
WIN, TS_LANE = (780.0, 930.0), 2
HGV = ("Heavy Vehicle", "Truck", "Bus")
EDGE_M = 30.0
FIG2_HEIGHT_PT = 190.0  # Figure 2, variant A: 468 x 190 pt


# --- data --------------------------------------------------------------------------------------------------------
def lane_centres(cars: pd.DataFrame, col: str = "lane_fixed") -> pd.DataFrame:
    """Car lane centres per 25 m bin (median d), running median over 5 bins, as a function of s."""
    c = cars[cars[col] >= 1]
    b = c["pos_lon"] // 25 * 25 + 12.5
    cen = c.groupby([b, c[col]])["pos_lat"].median().unstack().sort_index()
    return cen.rolling(5, center=True, min_periods=2).median()


def fig1_data():
    meta = json.loads((CHAIN / f"{REC}_meta.json").read_text(encoding="utf-8"))
    pers = meta["perspective"]
    length = meta["length_m"]
    cols = ["id", "datum", "class", "pos_lon", "pos_lat"]
    raw = pd.read_parquet(RUNS / f"{TAG}_nocorr.parquet", columns=cols)
    cor = pd.read_parquet(RUNS / f"{TAG}_view.parquet", columns=cols + ["lane_L2"])
    v3 = pd.read_parquet(
        CHAIN / f"{REC}_out.parquet",
        columns=[
            "id",
            "datum",
            "class",
            "pos_lon",
            "pos_lat",
            "lane_fixed",
            "is_changing_lane",
            "is_lateral_excursion",
        ],
    )
    inside = lambda d: d[(d["pos_lon"] > EDGE_M) & (d["pos_lon"] < length - EDGE_M)]  # noqa: E731
    cen = lane_centres(inside(v3[v3["class"] == "Car"]))
    ex = v3[v3["id"] == EX_ID].merge(cor[cor["id"] == EX_ID][["datum", "lane_L2"]], on="datum").sort_values("datum")
    ex["t"] = (ex["datum"] - ex["datum"].iloc[0]).dt.total_seconds()
    ex = ex[(ex["t"] >= EX_T[0]) & (ex["t"] <= EX_T[1])].copy()
    ex["t"] -= EX_T[0]
    return {"raw": inside(raw[raw["class"].isin(HGV)]), "cor": inside(cor[cor["class"].isin(HGV)]), "cen": cen, "ex": ex,
            "bounds": pers.get("view_boundaries_m") or [], "delta": pers.get("offset_view_m") or [], "length": length}  # fmt: skip


def overtakings(setting: str, col: str) -> tuple:
    """Robust in-lane overtakings of site1b_r05 dir1 exactly as Table 2 (``direction_measures.py`` with ``ANT_HMM_VARIANTS=1``): returns (samples, events)."""
    import exclusions
    from trajlab.analysis.quality.lane_metrics import order_swaps, robust_in_lane_overtakings

    meta = json.loads((RUNS / f"{TAG}_meta.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(RUNS / f"{TAG}_{setting}.parquet")
    df = df.merge(pd.read_parquet(HMM_RUNS / f"{TAG}_{setting}.parquet"), on=["id", "datum"], how="left")
    for c in ("lane_V1", "lane_V2", "lane_V2nc"):
        df[c] = df[c].fillna(-1).astype(int)
    ev = pd.read_parquet(RUNS / f"{TAG}_{setting}_events.parquet")
    df = (
        df[(df["pos_lon"] > EDGE_M) & (df["pos_lon"] < meta["length_m"] - EDGE_M)]
        .sort_values(["id", "datum"])
        .reset_index(drop=True)
    )
    df = exclusions.apply(df, meta["recording"], meta["direction"], "lane_L2")[0].reset_index(drop=True)
    swaps = order_swaps(df, max_lateral_m=1.5 * 3.75)
    rob = robust_in_lane_overtakings(swaps, df, lane_col=col, lane_changes=ev[ev["event_type"] == "lane_change"])
    t0 = df["datum"].min()
    rin = rob[rob["status"] == "in_lane"].assign(t=lambda r: (r["time"] - t0).dt.total_seconds())
    df["t"] = (df["datum"] - t0).dt.total_seconds()
    return df[["id", "t", "class", "pos_lon", col]].rename(columns={col: "lane"}), rin[
        ["t", "pos_lon", "lane_before", "class_pair"]
    ]


def fig2a_data(refresh: bool) -> dict:
    LOCAL.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, setting, col in (("pw", "nocorr", "lane_L2"), ("hmm", "view", "lane_V2")):
        fs, fe = LOCAL / f"ts_{key}.parquet", LOCAL / f"ts_{key}_events.parquet"
        if refresh or not fs.exists():
            s, e = overtakings(setting, col)
            s.to_parquet(fs)
            e.to_parquet(fe)
        out[key] = (pd.read_parquet(fs), pd.read_parquet(fe))
    return out


def curves(refresh: bool) -> dict:
    """Lane-change durations behind Figure 2(b) (processing chain with exclusions): n, median and 201 quantiles."""
    path = LOCAL / "fig2_curves.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    import chain_quality as F

    assert F.CHAIN == "view" and F.EXCLUDE and F.V3
    out, ev, _ = F.load_cache()
    lc = F.lane_changes(out, ev)
    q = np.linspace(0, 1, 201)
    car = lc.loc[lc["group"] == "car", "duration_s"].to_numpy()
    hgv = lc.loc[(lc["group"] == "HGV") & (lc["campaign"] == CAMPAIGN_LABELS["site1b"]), "duration_s"].to_numpy()
    res = {"lc": {"car": {"n": len(car), "median": float(np.median(car)), "q": np.quantile(car, q).tolist()},
                  "HGV campaign 1b": {"n": len(hgv), "median": float(np.median(hgv)), "q": np.quantile(hgv, q).tolist()}}}  # fmt: skip
    LOCAL.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res), encoding="utf-8")
    return res


# --- panels ------------------------------------------------------------------------------------------------------
def density_panel(fig, xa, ya, d, cen, bounds, delta, length, ylim, show_delta: bool, show_y: bool):
    xe = np.arange(0, length + 25, 25)
    ye = np.arange(ylim[0], ylim[1] + 0.2, 0.2)
    h = np.histogram2d(d["pos_lon"], d["pos_lat"], bins=[xe, ye])[0]
    h = h / np.maximum(h.sum(axis=1, keepdims=True), 1)  # share per s bin (independent of the traffic volume)
    z = np.where(h > 0, h, np.nan).T
    P.vector_heatmap(fig, xa, ya, xe, ye, np.nan_to_num(z.T), zmax=float(np.nanpercentile(z, 97)))
    for k, la in enumerate(cen.columns):
        fig.add_trace(go.Scatter(x=cen.index, y=cen[la], xaxis=xa, yaxis=ya, mode="lines", line=dict(color=P.CENTRE_LINE, width=0.6, dash=P.dash("dash")),
                                 name="car lane centres", legendgroup="cen", showlegend=show_delta and k == 0))  # fmt: skip
    edges = [EDGE_M, *bounds, length - EDGE_M]
    for b in bounds:
        fig.add_shape(
            type="line",
            x0=b,
            x1=b,
            y0=0,
            y1=1,
            xref=xa,
            yref=f"{ya} domain",
            line=dict(color=P.AXES, width=0.6, dash=P.dash("dot")),
        )
    for v in range(len(edges) - 1):
        mid = (edges[v] + edges[v + 1]) / 2
        txt = f"view {v + 1}" + (f"<br>{delta[v]:+.2f} m".replace("-", "−") if show_delta and v < len(delta) else "")
        fig.add_annotation(
            **P.small(txt, mid, 0.98, xa, f"{ya} domain", yanchor="top", bgcolor="rgba(255,255,255,0.8)")
        )
    fig.update_layout({P_ax(xa): dict(range=[0, length], title_text="s [m]", dtick=500),
                       P_ax(ya): dict(range=list(ylim), title_text="d [m]" if show_y else None, showticklabels=show_y, dtick=4)})  # fmt: skip


def head(fig, xa, ya, text):
    """Panel label above the axes (7 pt, outside the data)."""
    fig.add_annotation(
        **P.small(text, 0.0, 1.0, f"{xa} domain", f"{ya} domain", xanchor="left", yanchor="bottom", yshift=P.px(1.0))
    )


def P_ax(ref: str) -> str:
    """'x3' → 'xaxis3', 'y' → 'yaxis'."""
    return ("xaxis" if ref[0] == "x" else "yaxis") + ref[1:]


def runs(values: np.ndarray) -> list:
    """(start index, end index exclusive, value) of the constant runs."""
    v = np.asarray(values)
    cut = np.flatnonzero(np.diff(v) != 0) + 1
    st = np.r_[0, cut]
    en = np.r_[cut, len(v)]
    return [(a, b, v[a]) for a, b in zip(st, en)]


def vehicle_panel(fig, xa, ya, xs, ys, ex, cen):
    t = ex["t"].to_numpy()
    s = ex["pos_lon"].to_numpy()
    c = np.column_stack(
        [
            np.interp(s, cen.index.to_numpy(), cen[la].interpolate(limit_direction="both").to_numpy())
            for la in cen.columns
        ]
    )
    lo, hi = np.nanmin(c[:, 0]) - 2.0, np.nanmax(c[:, -1]) + 4.2
    for i, la in enumerate(cen.columns):
        fig.add_trace(
            go.Scatter(
                x=t,
                y=c[:, i],
                xaxis=xa,
                yaxis=ya,
                mode="lines",
                line=dict(color=P.CENTRE_LINE, width=0.6, dash=P.dash("dash")),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    for i in range(c.shape[1] - 1):
        fig.add_trace(go.Scatter(x=t, y=(c[:, i] + c[:, i + 1]) / 2, xaxis=xa, yaxis=ya, mode="lines", name="lane boundary",
                                 line=dict(color=P.AXES, width=0.6), showlegend=i == 0, legendgroup="bnd"))  # fmt: skip
    for a, b, v in runs(ex["is_changing_lane"].to_numpy()):
        if v:
            fig.add_shape(
                type="rect",
                x0=t[a],
                x1=t[b - 1],
                y0=0,
                y1=1,
                xref=xa,
                yref=f"{ya} domain",
                fillcolor=P.SHADE,
                line_width=0,
                layer="below",
            )
            fig.add_annotation(**P.small("lane change", (t[a] + t[b - 1]) / 2, 0.99, xa, f"{ya} domain", yanchor="top"))
    exc = [(t[a], t[b - 1]) for a, b, v in runs(ex["is_lateral_excursion"].to_numpy()) if v]
    if exc:
        x0, x1 = exc[0][0], exc[-1][1]
        y = lo + 0.74 * (hi - lo)
        tick = 0.04 * (hi - lo)
        fig.add_trace(go.Scatter(x=[x0, x0, x1, x1], y=[y - tick, y, y, y - tick], xaxis=xa, yaxis=ya, mode="lines",
                                 line=dict(color=P.TEXT, width=0.75), showlegend=False, hoverinfo="skip"))  # fmt: skip
        fig.add_annotation(**P.small("lateral excursion", (x0 + x1) / 2, 0.99, xa, f"{ya} domain", yanchor="top"))
    fig.add_trace(
        go.Scatter(
            x=t, y=ex["pos_lat"], xaxis=xa, yaxis=ya, mode="lines", name="HGV d(t)", line=dict(color=P.HGV, width=1.0)
        )
    )
    fig.update_layout(
        {
            P_ax(xa): dict(range=[t[0], t[-1]], showticklabels=False),
            P_ax(ya): dict(range=[lo, hi], title_text="d [m]", dtick=4),
        }
    )
    for (xr, yr), col, name in zip(((xs[0], ys[0]), (xs[1], ys[1])), ("lane_L2", "lane_fixed"), ("point-wise", "HMM")):
        lab = ex[col].to_numpy()
        for a, b, v in runs(lab):
            x0, x1 = t[a] - 0.05, (t[b] if b < len(t) else t[-1]) - 0.05
            fig.add_shape(
                type="rect",
                x0=x0,
                x1=x1,
                y0=0,
                y1=1,
                xref=xr,
                yref=f"{yr} domain",
                line_width=0,
                fillcolor=P.LANE_COLORS.get(int(v), "#ccc"),
            )
            fig.add_annotation(
                **P.small(str(int(v)), (x0 + x1) / 2, 0.5, xr, f"{yr} domain", color=P.LANE_TEXT.get(int(v), P.TEXT))
            )
        fig.update_layout({P_ax(xr): dict(range=[t[0], t[-1]], showticklabels=xr == xs[1], showgrid=False, ticks="outside" if xr == xs[1] else "",
                                          title_text="t [s]" if xr == xs[1] else None),
                           P_ax(yr): dict(range=[0, 1], showticklabels=False, ticks="", showgrid=False)})  # fmt: skip
        fig.add_annotation(**P.small(name, -0.01, 0.5, f"{xr} domain", f"{yr} domain", xanchor="right"))


def timespace_panel(fig, xa, ya, samples, events, label, show_y, legend):
    """Vehicles that use lane 2 in the window: the whole trajectory as a light grey line (context), the part labelled
    lane 2 on top in the class style; robust in-lane overtakings in lane 2 as red crosses."""
    d = samples[(samples["t"] >= WIN[0]) & (samples["t"] <= WIN[1])]
    d = d[np.rint(d["t"] * 10) % 5 == 0]  # 2 Hz is enough at this scale
    users = d.loc[d["lane"] == TS_LANE, "id"].unique()
    d = d[d["id"].isin(users)].sort_values(["id", "t"])
    cx, cy = [], []
    drawn = {}
    for _, v in d.groupby("id"):
        cx += list(v["t"]) + [None]
        cy += list(v["pos_lon"]) + [None]
    fig.add_trace(go.Scatter(x=cx, y=cy, xaxis=xa, yaxis=ya, mode="lines", line=dict(color=P.CONTEXT, width=0.5),
                             name="trajectory (other lane)", legendgroup="ctx", showlegend=legend, hoverinfo="skip"))  # fmt: skip
    for cls, sel, col, dash, w in (("medium vehicles", ~d["class"].isin(HGV + ("Car",)), P.ACCENT, "dot", 0.9),
                                   ("car", d["class"] == "Car", P.CAR, "solid", 0.75),
                                   ("HGV", d["class"].isin(HGV), P.HGV, "dash", 0.9)):  # fmt: skip
        xs, ys = [], []
        for _, v in d[sel].groupby("id"):
            for a, b, inl in runs((v["lane"] == TS_LANE).to_numpy()):
                if inl:
                    xs += list(v["t"].iloc[max(a - 1, 0) : b]) + [None]
                    ys += list(v["pos_lon"].iloc[max(a - 1, 0) : b]) + [None]
        drawn[cls] = xs.count(None)
        fig.add_trace(go.Scatter(x=xs, y=ys, xaxis=xa, yaxis=ya, mode="lines", line=dict(color=col, width=w, dash=P.dash(dash)),
                                 name=cls, legendgroup=cls, showlegend=legend, hoverinfo="skip"))  # fmt: skip
    e = events[(events["t"] >= WIN[0]) & (events["t"] <= WIN[1]) & (events["lane_before"] == TS_LANE)]
    fig.add_trace(go.Scatter(x=e["t"], y=e["pos_lon"], xaxis=xa, yaxis=ya, mode="markers", name="in-lane overtaking",
                             marker=dict(symbol="x-thin", size=P.MARKER_PT, color=P.EVENT, line=dict(width=0.5, color=P.EVENT)),
                             showlegend=legend, legendgroup="ev"))  # fmt: skip
    head(fig, xa, ya, label)
    fig.update_layout({P_ax(xa): dict(range=list(WIN), title_text="t [s]", dtick=50),
                       P_ax(ya): dict(range=[0, samples["pos_lon"].max()], title_text="s [m]" if show_y else None, showticklabels=show_y, dtick=500)})  # fmt: skip
    # events in lane 2, events in all lanes, lane-2 pieces of medium vehicles drawn
    return len(e), int(((events["t"] >= WIN[0]) & (events["t"] <= WIN[1])).sum()), drawn["medium vehicles"]


def ecdf_panel(fig, xa, ya, cv, legend, classes=False):
    summary = json.loads((RESULTS / "highd_summary.json").read_text(encoding="utf-8"))
    hd = summary["lc_durations_ecdf"]["car"]
    q = np.linspace(0, 1, 201)
    # the public highD file holds the quantiles 0.005..0.995 only (no single minimum / maximum; licence: aggregates only) and names its levels
    q_hd = np.asarray(summary["quantile_levels"]) if "quantile_levels" in summary else q
    for name, x, col, dash, y in (("car", cv["lc"]["car"]["q"], P.CAR, "solid", q), ("HGV", cv["lc"]["HGV campaign 1b"]["q"], P.HGV, "dash", q),
                                  ("highD", hd, P.HIGHD, "solid", q_hd)):  # fmt: skip
        fig.add_trace(go.Scatter(x=x, y=y, xaxis=xa, yaxis=ya, mode="lines", line=dict(color=col, width=P.TRACE_LINE_PT, dash=P.dash(dash)),
                                 name=name, legendgroup=name, showlegend=legend and (classes or name == "highD")))  # fmt: skip
    fig.update_layout({P_ax(xa): dict(range=[0, 15], title_text="lane-change duration [s]", dtick=2),
                       P_ax(ya): dict(range=[0, 1], title_text="ECDF [–]", dtick=0.25)})  # fmt: skip


L_CEN = ("car lane center", {"color": P.CENTRE_LINE, "dash": "dash", "width": 0.6})
L_BND = ("lane boundary", {"color": P.AXES, "width": 0.6})
L_HGVD = ("HGV d(t)", {"color": P.HGV, "width": 1.0})
L_CAR = ("car", {"color": P.CAR})
L_HGV = ("HGV", {"color": P.HGV, "dash": "dash"})
L_OTH = ("medium vehicles", {"color": P.ACCENT, "dash": "dot", "width": 0.9})
L_CTX = ("other lane", {"color": P.CONTEXT, "width": 0.75})
L_EV = ("in-lane overtaking", {"color": P.EVENT, "symbol": "x-thin"})
L_HD = ("highD car", {"color": P.HIGHD})


# --- figures -----------------------------------------------------------------------------------------------------
def figure1(d1, ts, variant: str) -> tuple:
    """Bands from the top: legend 4.5 mm, panel labels 3.5 mm, row 1; variant B adds row 2 (Figure 2(a))."""
    H, hrow = (55.0, 36.0) if variant == "A" else (76.0, 27.0)
    fig = go.Figure()
    top = H - (8.0 if variant == "A" else 11.5)
    bot = top - hrow
    ylim = (float(np.nanmin(d1["cen"].to_numpy()) - 2.5), float(np.nanmax(d1["cen"].to_numpy()) + 4.5))
    x1, y1 = P.box(fig, 1, 10.0, bot, 41.0, hrow, H)
    x2, y2 = P.box(fig, 2, 53.0, bot, 41.0, hrow, H)
    x3, y3 = P.box(fig, 3, 107.0, bot + 10.0, 57.0, hrow - 10.0, H)
    x4, y4 = P.box(fig, 4, 107.0, bot + 5.2, 57.0, 3.8, H)
    x5, y5 = P.box(fig, 5, 107.0, bot + 0.6, 57.0, 3.8, H)
    hb = bot - 9.0 - 3.5 - 9.0
    if variant == "B":
        x6, y6 = P.box(fig, 6, 10.0, 9.0, 74.0, hb, H)
        x7, y7 = P.box(fig, 7, 90.0, 9.0, 74.0, hb, H)
    P.apply(fig, height_mm=H, legend=True)
    density_panel(fig, x1, y1, d1["raw"], d1["cen"], d1["bounds"], d1["delta"], d1["length"], ylim, False, True)
    density_panel(fig, x2, y2, d1["cor"], d1["cen"], d1["bounds"], d1["delta"], d1["length"], ylim, True, False)
    head(fig, x1, y1, "HGV positions, no correction")
    head(fig, x2, y2, f"HGV positions, offset δ{P.sub('v')} per view")
    vehicle_panel(fig, x3, y3, (x4, x5), (y4, y5), d1["ex"], d1["cen"])
    head(fig, x3, y3, f"HGV {EX_ID}")
    letters = [("a", 0.0, top + 3.6), ("b", 97.0, top + 3.6)]
    res = {}
    if variant == "B":
        res["pw"] = timespace_panel(fig, x6, y6, *ts["pw"], "lane 2, point-wise GMM, no correction", True, True)
        res["hmm"] = timespace_panel(fig, x7, y7, *ts["hmm"], "lane 2, HMM (V3), offset per view", False, False)
        letters.append(("c", 0.0, 9.0 + hb + 3.6))
    P.legend(fig, [L_CEN, L_BND, L_HGVD], 10.0, H - 2.3, H)
    if variant == "B":
        P.legend(fig, [L_CAR, L_HGV, L_OTH, L_CTX, L_EV], 10.0, H - 5.8, H)
    P.panel_letters(fig, letters, H)
    return fig, H, res


def figure2(ts, cv, variant: str) -> tuple:
    """Variant A: (a) the two time-space diagrams over about two thirds of the 468 pt width, (b) the ECDF of the
    lane-change durations; 190 pt high. Variant B: (b) alone, half the text width (Figure 1 B carries (a))."""
    res = {}
    fig = go.Figure()
    if variant == "A":
        H = FIG2_HEIGHT_PT / P.PT_PER_MM
        top = H - 8.0
        h = top - 9.0
        x1, y1 = P.box(fig, 1, 10.0, 9.0, 48.0, h, H)
        x2, y2 = P.box(fig, 2, 61.0, 9.0, 48.0, h, H)
        x3, y3 = P.box(fig, 3, 123.0, 9.0, 41.0, h, H)
        P.apply(fig, height_mm=H, legend=True)
        res["pw"] = timespace_panel(fig, x1, y1, *ts["pw"], "point-wise, no correction", True, True)
        res["hmm"] = timespace_panel(fig, x2, y2, *ts["hmm"], "HMM, offset per view", False, False)
        ecdf_panel(fig, x3, y3, cv, True, classes=False)
        medium = res["pw"][2] + res["hmm"][2] > 0
        items = [L_CAR, L_HGV, *([L_OTH] if medium else []), L_CTX, L_EV, L_HD]
        P.legend(fig, items, 10.0, H - 2.3, H)
        P.panel_letters(fig, [("a", 0.0, top + 3.6), ("b", 113.0, top + 3.6)], H)
    else:
        H, W = 34.0, P.TEXTWIDTH_MM / 2
        top = H - 8.0
        x3, y3 = P.box(fig, 3, 10.0, 9.0, W - 11.0, top - 9.0, H, width_mm=W)
        P.apply(fig, height_mm=H, width_mm=W, legend=True)
        ecdf_panel(fig, x3, y3, cv, True, classes=True)
        P.legend(fig, [L_CAR, L_HGV, L_HD], 10.0, H - 2.3, H, width_mm=W)
        P.panel_letters(fig, [("b", 0.0, top + 3.6)], H, width_mm=W)
    return fig, H, res


def test_pdf(stems: dict) -> None:
    """Procedia test page: the figures at 100 % (165 mm) with a dummy caption (elsarticle 3p, Times), compiled with tectonic."""
    import shutil
    import subprocess

    tex = tl_env.get("TRAJLAB_TEX") or shutil.which("tectonic")
    if not tex:
        print("no tectonic: test PDF skipped")
        return
    body = []
    for v in ("A", "B"):
        for k in ("1", "2"):
            body += [r"\begin{figure}[!ht]\centering", rf"\includegraphics{{fig{k}_{v}.pdf}}",
                     rf"\caption{{Variant {v}, Figure {k}. Dummy caption in the Procedia style to check the size of the labels against the caption text (8 pt).}}",
                     r"\end{figure}"]  # fmt: skip
        body.append(r"\clearpage")
    doc = "\n".join([r"\documentclass[3p,times]{elsarticle}", r"\usepackage{graphicx}", r"\geometry{textwidth=165mm}",
                     r"\begin{document}", r"\noindent\rule{\textwidth}{0.4pt}", *body, r"\end{document}"])  # fmt: skip
    (OUT / "figures_test.tex").write_text(doc, encoding="utf-8")
    r = subprocess.run([tex, "figures_test.tex"], cwd=OUT, capture_output=True, text=True)
    print("tectonic", r.returncode, r.stderr[-400:] if r.returncode else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    d1 = fig1_data()
    ts = fig2a_data(args.refresh)
    cv = curves(args.refresh)
    heights, counts = {}, {}
    for v in ("A", "B"):
        f1, h1, r1 = figure1(d1, ts, v)
        P.save(f1, OUT / f"fig1_{v}")
        f2, h2, r2 = figure2(ts, cv, v)
        P.save(f2, OUT / f"fig2_{v}")
        heights[v] = (h1, h2, f2.layout.width / P.PT_PER_MM)
        counts.update(r1 or r2)
    test_pdf({})
    ex = d1["ex"]
    pw, hm = ts["pw"][1], ts["hmm"][1]
    lines = ["# Numbers behind Figures 1 and 2", "",
             "| variant | Figure 1 | Figure 2 | total |", "|---|---|---|---|",
             *[f"| {v} | 165 × {a:.0f} mm | {w:.0f} × {b:.0f} mm | {a + b:.0f} mm |" for v, (a, b, w) in heights.items()], "",
             "## Figure 1", "",
             f"- (a) Site 1, campaign 1b, site1b_r05 dir1, view boundaries {d1['bounds']} m, δ_v = {[round(x, 2) for x in d1['delta']]} m; "
             f"HGV samples {len(d1['cor'])} (30 m from either end excluded).",
             f"- (b) HGV {EX_ID}, t = {EX_T[0]:.0f}–{EX_T[1]:.0f} s of its track: point-wise label changes "
             f"{int((np.diff(ex['lane_L2'].to_numpy()) != 0).sum())}, HMM label changes {int((np.diff(ex['lane_fixed'].to_numpy()) != 0).sum())}.", "",
             "## Figure 2", "",
             f"- (a) site1b_r05 dir1, lane {TS_LANE}, t = {WIN[0]:.0f}–{WIN[1]:.0f} s: robust in-lane overtakings in lane {TS_LANE} — point-wise without "
             f"correction {counts['pw'][0]} (all lanes {counts['pw'][1]}), HMM V3 with the per-view offset {counts['hmm'][0]} (all lanes {counts['hmm'][1]}). "
             f"Whole direction (lane {TS_LANE} / all lanes): {int((pw['lane_before'] == TS_LANE).sum())} / {len(pw)} vs "
             f"{int((hm['lane_before'] == TS_LANE).sum())} / {len(hm)}.",
             f"- (b) lane changes (paper chain, exclusions, without near_road_end): cars n = {cv['lc']['car']['n']}, median "
             f"{cv['lc']['car']['median']:.2f} s; HGVs campaign 1b n = {cv['lc']['HGV campaign 1b']['n']}, median {cv['lc']['HGV campaign 1b']['median']:.2f} s; "
             "highD cars from `highd_summary.json`.", ""]  # fmt: skip
    (RESULTS / "figure_numbers.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
