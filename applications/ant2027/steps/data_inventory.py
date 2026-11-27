# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Inventory of the raw drone recordings (read-only).

Folders come from ``TRAJLAB_SITE1_RAW_DIR`` and ``TRAJLAB_SITE2_RAW_DIR`` (no defaults) and the campaign folders and
files from the private name mapping (``recordings.names``). Every file is read with the private reader
(``common.raw_reader``; parquet cache in the paper cache folder; nothing is written next to the raw data), and per
file the inventory lists format,
tracks, duration, frame rate, extent along the road, class mix, entry/exit gates and the share of
tracks that start or end inside the section (a hint of camera seams or fragmentation). Files that
are byte-identical copies of each other are reported as duplicates (``site2x``: a copy of campaign 1b). Rows are
named by the new keys only (site, campaign, recording).

Writes ``data_inventory.md`` and ``data_inventory.csv`` to the results folder (``common.RESULTS``).
"""

import hashlib
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import CACHE_ROOT, RESULTS, to_markdown
from recordings import names, site_folder


def head_hash(path: Path, n: int = 5_000_000) -> str:
    with open(path, "rb") as f:
        return hashlib.sha1(f.read(n)).hexdigest()[:12] + f"-{path.stat().st_size}"


def inspect(args) -> dict:
    site, campaign, key, path = args
    warnings.filterwarnings("ignore")
    from common import raw_reader

    read_raw = raw_reader()
    path = Path(path)
    row = {"site": site, "campaign": campaign, "recording": key, "size_mb": round(path.stat().st_size / 1e6, 1),
           "fingerprint": head_hash(path)}  # fmt: skip
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().strip()
    row["export_format"] = header.startswith("Track ID;") and "Trajectory(x [m]" in header
    df = read_raw(path, cache_dir=CACHE_ROOT / "raw")
    if df.empty:
        return row
    t = df.sort_values(["id", "time_sec"])
    dt = t.groupby("id")["time_sec"].diff().dropna()
    xy = df[["utm_x", "utm_y"]].to_numpy()
    centre = xy.mean(axis=0)
    axis = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
    s = (xy - centre) @ axis
    s_min, s_max = float(np.percentile(s, 0.5)), float(np.percentile(s, 99.5))
    ends = df.assign(s=s).groupby("id")["s"].agg(["first", "last"])
    margin = 50.0
    inside = lambda v: (v > s_min + margin) & (v < s_max - margin)  # noqa: E731
    cls = df.groupby("id")["class"].first().value_counts()
    row.update(
        tracks=int(df["id"].nunique()),
        duration_s=round(float(df["time_sec"].max() - df["time_sec"].min()), 1),
        frame_rate_hz=round(float(1.0 / dt.median()), 2) if len(dt) else np.nan,
        section_length_m=round(s_max - s_min, 0),
        axis_bearing_deg=round(float(np.degrees(np.arctan2(axis[0], axis[1])) % 180), 1),
        direction_split=f"{int((df.groupby('id')['orientation'].first() > 0).sum())}/{int((df.groupby('id')['orientation'].first() < 0).sum())}",  # noqa: E501
        classes=", ".join(f"{k} {v}" for k, v in cls.items()),
        hgv_share=round(float(cls[[c for c in cls.index if c in ("Heavy Vehicle", "Bus", "Trailer")]].sum() / cls.sum()), 3),  # noqa: E501
        starts_inside=round(float(inside(ends["first"]).mean()), 3),
        ends_inside=round(float(inside(ends["last"]).mean()), 3),
        gates=", ".join(sorted(set(df["entry_gate"]) | set(df["exit_gate"]))[:8]),
        median_speed_kmh=round(float(df["vel"].median()), 1),
        share_below_60kmh=round(float((df["vel"] < 60).mean()), 3),
    )  # fmt: skip
    print(key, row["tracks"], "tracks", flush=True)
    return row


def main():
    mapping = names()
    jobs = []
    lines = ["# Data inventory", ""]
    for site, s in mapping["sites"].items():
        base = site_folder(site, mapping)
        if base is None or not base.exists():
            lines.append(f"- **{site}**: not reachable (set `{s['env'][0]}`).")
            continue
        camps = [c for c, v in mapping["campaigns"].items() if v["site"] == site and (base / v["folder"]).is_dir()]
        lines.append(f"- **{site}** (`{s['env'][0]}`): campaigns " + ", ".join(f"`{c}`" for c in camps))
        for c in camps:
            folder = base / mapping["campaigns"][c]["folder"]
            jobs += [(site, c, k, str(folder / r["file"])) for k, r in mapping["recordings"].items()
                     if r["campaign"] == c and (folder / r["file"]).is_file()]  # fmt: skip
    if not jobs:
        found = "\n".join(lines[2:])
        raise SystemExit(f"data_inventory: no raw recording found.\n{found}\nGive the raw-data folders with "
                         "--site1 / --site2 or TRAJLAB_SITE1_RAW_DIR / TRAJLAB_SITE2_RAW_DIR (see data_layout.md).")  # fmt: skip
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(inspect, jobs))
    table = pd.DataFrame(rows)
    dup = table.groupby("fingerprint")["campaign"].transform(
        lambda s: ", ".join(sorted(set(s))) if s.nunique() > 1 else ""
    )
    table["identical_copy_in"] = dup
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "data_inventory.csv", index=False)
    show = table.set_index("recording")
    cols = ["size_mb", "export_format", "tracks", "duration_s", "frame_rate_hz", "section_length_m",
            "axis_bearing_deg", "direction_split", "hgv_share", "starts_inside", "ends_inside", "median_speed_kmh",
            "share_below_60kmh", "identical_copy_in"]  # fmt: skip
    lines += ["", "## Files", "", to_markdown(show[cols], "{:.4g}"), "", "## Classes and gates", "",
              to_markdown(show[["classes", "gates"]])]  # fmt: skip
    (RESULTS / "data_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(show[cols].to_string())


if __name__ == "__main__":
    main()
