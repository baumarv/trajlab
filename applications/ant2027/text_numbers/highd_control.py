# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""highD with the same code (paper chain) and as a negative control for the HGV offset.

highD (Krajewski et al. 2018) is read directly from the zip on the institute share (``TRAJLAB_HIGHD_ZIP``, read-only;
never extracted). Per recording and driving direction the raw tracks are converted to the internal format:
``pos_lon`` along the direction of travel (x of the bounding-box centre, sign by ``drivingDirection``), ``pos_lat``
positive to the left of the direction of travel (image y points down: direction 2 → −y, direction 1 → +y), classes
Car / Truck, ``length`` = highD ``width``, 25 Hz. The paper chain then runs unchanged (projection skipped, per-view
offset, restricted GMM, HMM, M&P with the track-end cut, 10 Hz output, surroundings); site setting: number of lanes
from the lane markings. A second, light run without the correction (Savitzky-Golay, no lanes) gives the uncorrected
HGV positions for the negative control.

Only aggregates leave the process (licence: no redistribution of highD data); per-recording outputs are cached in
``<cache>/p14_highd`` (local only). The paper compares no accelerations with highD: their percentiles are no longer
computed here (the M&P kinematics stay part of the chain).

Writes ``<out>/results/highd_control.md`` and ``highd_summary.json`` (aggregates for Figure 2).
"""

# ruff: noqa: E501
import os
from trajlab import env as tl_env

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CACHE_ROOT, RESULTS, config_from, to_markdown  # noqa: E402

HIGHD_ZIP = tl_env.get("TRAJLAB_HIGHD_ZIP", "")  # path to highd-dataset-v1.0.zip (not distributed)
CACHE = CACHE_ROOT / "p14_highd"
EDGE_M = 30.0
OUT_COLS = [
    "id",
    "datum",
    "class",
    "pos_lon",
    "pos_lat",
    "speed",
    "acceleration",
    "lane_fixed",
    "id_front",
    "clearance_front",
]


def highd_frames(i: int) -> list:
    """Internal-format frames of recording ``i``: [(direction, n_lanes, df)]."""
    import geopandas as gpd

    z = zipfile.ZipFile(HIGHD_ZIP)
    rm = pd.read_csv(io.BytesIO(z.read(f"data/{i:02d}_recordingMeta.csv"))).iloc[0]
    tr = pd.read_csv(
        io.BytesIO(z.read(f"data/{i:02d}_tracks.csv")), usecols=["frame", "id", "x", "y", "width", "height"]
    )
    tm = pd.read_csv(io.BytesIO(z.read(f"data/{i:02d}_tracksMeta.csv"))).set_index("id")
    t0 = pd.Timestamp("2017-01-01") + pd.Timedelta(days=int(i))
    out = []
    for direction, markings in ((1, rm["upperLaneMarkings"]), (2, rm["lowerLaneMarkings"])):
        ids = tm.index[tm["drivingDirection"] == direction]
        d = tr[tr["id"].isin(ids)]
        sign = 1.0 if direction == 2 else -1.0
        xc, yc = d["x"].to_numpy() + d["width"].to_numpy() / 2, d["y"].to_numpy() + d["height"].to_numpy() / 2
        lon = sign * xc
        lat = -sign * yc  # left of the direction of travel positive
        df = pd.DataFrame({"id": d["id"].to_numpy(), "datum": t0 + pd.to_timedelta(d["frame"].to_numpy() / float(rm["frameRate"]), unit="s"),
                           "pos_lon": lon - lon.min(), "pos_lat": lat - lat.min(), "class": tm.loc[d["id"], "class"].to_numpy(),
                           "length": d["width"].to_numpy()})  # fmt: skip
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["pos_lon"], df["pos_lat"]))
        out.append((direction, len(str(markings).split(";")) - 1, gdf))
    return out


def config(n_lanes: int, correction: str, light: bool = False):
    d = {"lanes": {"n_main_lanes": n_lanes, "auxiliary_lane_zones": []},
         "perspective": {"correction": correction}, "surroundings": {"enabled": True}}  # fmt: skip
    if light:
        d.update({"kinematics": {"method": "savgol"}, "lanes": {"enabled": False, "n_main_lanes": n_lanes},
                  "lane_change": {"enabled": False}, "surroundings": {"enabled": False}})  # fmt: skip
    else:
        d["lanes"].update({"gmm_model": "restricted", "assignment_method": "hmm"})
        d["kinematics"] = {"mp": {"trim_track_ends_sec": 2.0}}
    return config_from(d)


def run(i: int):
    warnings.filterwarnings("ignore")
    import trajlab

    CACHE.mkdir(parents=True, exist_ok=True)
    for direction, n_lanes, gdf in highd_frames(i):
        tag = f"{i:02d}_{direction}"
        if (CACHE / f"{tag}_meta.json").exists():
            continue
        res = trajlab.run_pipeline_detailed(gdf, None, config(n_lanes, "class_offset_empirical_view"))
        out, ev = res.tracks, res.events
        meta = trajlab.run_metadata(out)
        o = pd.DataFrame(out[[c for c in OUT_COLS if c in out.columns]])
        o.attrs = {}
        o.to_parquet(CACHE / f"{tag}_out.parquet")
        e = pd.DataFrame(ev if ev is not None else [])
        e.attrs = {}
        e.to_parquet(CACHE / f"{tag}_events.parquet")
        raw = trajlab.run_pipeline(gdf, None, config(n_lanes, "none", light=True))
        r = pd.DataFrame(raw[["id", "datum", "class", "pos_lon", "pos_lat"]])
        r.attrs = {}
        r.to_parquet(CACHE / f"{tag}_nocorr.parquet")
        (CACHE / f"{tag}_meta.json").write_text(json.dumps({"recording": i, "direction": direction, "n_lanes": n_lanes,
                                                            "length_m": float(o["pos_lon"].max()), "perspective": meta.get("perspective"),
                                                            "mp_counters": meta.get("mp_counters")}, default=str), encoding="utf-8")  # fmt: skip
    print(i, "done", flush=True)


def load():
    outs, evs, raws, metas = [], [], [], []
    for p in sorted(CACHE.glob("*_meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        tag = p.name[: -len("_meta.json")]
        keys = {"campaign": "highD", "recording": f"{m['recording']:02d}", "direction": str(m["direction"])}
        o = pd.read_parquet(CACHE / f"{tag}_out.parquet")
        o = o[(o["pos_lon"] > EDGE_M) & (o["pos_lon"] < m["length_m"] - EDGE_M)]
        outs.append(o.assign(**keys))
        e = pd.read_parquet(CACHE / f"{tag}_events.parquet")
        if len(e):
            evs.append(e.rename(columns={"direction": "event_direction"}).assign(**keys))
        r = pd.read_parquet(CACHE / f"{tag}_nocorr.parquet")
        raws.append(r[(r["pos_lon"] > EDGE_M) & (r["pos_lon"] < m["length_m"] - EDGE_M)].assign(**keys))
        metas.append(m)
    return (
        pd.concat(outs, ignore_index=True),
        pd.concat(evs, ignore_index=True),
        pd.concat(raws, ignore_index=True),
        metas,
    )


def near_share(out: pd.DataFrame, lat: pd.DataFrame) -> dict:
    """Share of HGV samples within ±0.5 m of a car lane centre (car medians per lane and 10 m bin, paper chain labels)."""
    res = {}
    for (rec, dr), g in out.groupby(["recording", "direction"]):
        cars = g[(g["class"] == "Car") & (g["lane_fixed"] >= 1)]
        cen = cars.groupby([(cars["pos_lon"] // 10).astype(int), cars["lane_fixed"]])["pos_lat"].median().unstack()
        for name, src in (("per view", g), ("none", lat[(lat["recording"] == rec) & (lat["direction"] == dr)])):
            h = src[src["class"] == "Truck"]
            cc = cen.reindex((h["pos_lon"] // 10).astype(int)).to_numpy()
            if not cc.size:
                continue
            d = np.nanmin(np.abs(h["pos_lat"].to_numpy()[:, None] - cc), axis=1)
            ok = np.isfinite(d)
            r = res.setdefault(name, [0, 0])
            r[0] += int((d[ok] <= 0.5).sum())
            r[1] += int(ok.sum())
    return {k: 100 * v[0] / max(v[1], 1) for k, v in res.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recordings", default="1,4,7,11,15,58", help="comma list or 'all'")
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    recs = list(range(1, 61)) if args.recordings == "all" else [int(x) for x in args.recordings.split(",")]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, recs))
    os.environ["ANT_CHAIN"] = "view"
    import chain_quality as Q

    out, ev, raw, metas = load()
    out = out[out["recording"].astype(int).isin(recs)]
    lc = Q.lane_changes(out, ev)
    lc_t = lc.groupby("group")["duration_s"].agg(n="size", median="median", share_below_4s=lambda x: (x < 4).mean())
    cf = Q.car_following(out, **Q.CF)
    vc = cf[cf["pair"] == "car-car"].groupby(["recording", "direction", "id"])["gap_s"].median().to_numpy()
    vh = cf[cf["pair"] == "car behind HGV"].groupby(["recording", "direction", "id"])["gap_s"].median().to_numpy()
    rng = np.random.default_rng(0)
    boot = (
        [np.median(rng.choice(vh, len(vh))) - np.median(rng.choice(vc, len(vc))) for _ in range(2000)]
        if len(vh) and len(vc)
        else [np.nan]
    )
    delta = [(m["recording"], m["direction"], v.get("view"), round(v.get("chosen_delta", np.nan), 3))
             for m in metas if m["recording"] in recs for v in ((m.get("perspective") or {}).get("views") or [])]  # fmt: skip
    offs = np.array([x[3] for x in delta], dtype=float)
    share = near_share(out, raw[raw["recording"].astype(int).isin(recs)])
    summary = {"recordings": recs, "lc": lc_t.round(3).to_dict(),
               "lc_durations_ecdf": {g: np.quantile(x["duration_s"], np.linspace(0, 1, 201)).round(3).tolist() for g, x in lc.groupby("group")},
               "gap_ecdf": {p: np.quantile(x["gap_s"], np.linspace(0, 1, 201)).round(3).tolist() for p, x in cf.groupby("pair") if len(x) > 1000},
               "cf_vehicles": {"car-car": len(vc), "car behind HGV": len(vh)},
               "contrast": [float(np.median(vh) - np.median(vc)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               "car_car_gap_median": float(np.median(vc)), "offsets": delta, "near_share": share}  # fmt: skip
    (RESULTS / "highd_summary.json").write_text(json.dumps(summary, default=float), encoding="utf-8")
    lines = ["# highD with the same code (paper chain)", "",
             f"Recordings {recs} (locations 1–6), both directions; aggregates only (highD licence). Chain: per-view offset, restricted "
             "GMM, HMM, M&P with the track-end cut (2 s), 10 Hz output, 30 m edge filter; highD classes Car / Truck (Truck = HGV).", "",
             "## Lane changes (our step (ii) detector on highD positions; without near_road_end)", "", to_markdown(lc_t, "{:.3g}"), "",
             "## Car following (same leader ≥ 15 s, lateral < 2 m)", "",
             f"Vehicles car-car {len(vc)}, car behind HGV {len(vh)}; median net time gap car-car {np.median(vc):.2f} s; contrast car behind HGV − "
             f"car-car {summary['contrast'][0]:+.2f} s (95 % CI {summary['contrast'][1]:+.2f}, {summary['contrast'][2]:+.2f}; bootstrap over vehicles).", "",
             "## Negative control: HGV offset per view (top-down camera)", "",
             f"Estimated offsets δ (recording, direction, view, m): {delta}", "",
             f"|δ|: median {np.nanmedian(np.abs(offs)):.2f} m, max {np.nanmax(np.abs(offs)):.2f} m. HGV samples within ±0.5 m of a car lane centre: "
             + ", ".join(f"{k} {v:.1f} %" for k, v in share.items()) + ".", ""]  # fmt: skip
    (RESULTS / "highd_control.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
