# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Registry of the drone recordings used in the ANT 2027 evaluations (paths from environment variables only).

The data are drone recordings at two German freeway sites (not public): site 1 with campaigns 1a and 1b, site 2 with
campaign 2. Keys: campaign ``site1a`` / ``site1b`` / ``site2``, recording ``<campaign>_r<NN>`` (e.g. ``site1b_r05``),
direction ``pos`` / ``neg`` (orientation +1 / -1; written ``dir1`` / ``dir2`` in labels and site files).

* Raw data: ``TRAJLAB_SITE1_RAW_DIR`` and ``TRAJLAB_SITE2_RAW_DIR`` (the folders that hold the campaign folders; no
  default, the data are not public).
* The raw folders and files behind the keys and the site files come from the private name mapping
  ``inputs/private/site_names.json`` and ``inputs/private/sites/<site>_<dir>.yaml``; they are provided together with
  the recordings and their reader, on request. Without them the reproduction stops with that message.

``n_main_lanes`` here is the fallback of the site file.
"""

import json
from pathlib import Path

from trajlab import env as tl_env

from common import CACHE_ROOT, INPUTS

PRIVATE = INPUTS / "private"
NAMES = PRIVATE / "site_names.json"
SITES = PRIVATE / "sites"
#: Campaign key -> label of the tables and figures (as the paper, Table 1).
CAMPAIGN_LABELS = {"site1a": "Site 1, campaign 1a", "site1b": "Site 1, campaign 1b", "site2": "Site 2, campaign 2"}
#: Direction code (orientation sign) -> label.
DIRECTION_LABELS = {"pos": "dir1", "neg": "dir2"}
MISSING = (
    "The drone recordings of the ANT 2027 paper are not public: the recordings, their reader and the name mapping "
    "(inputs/private/site_names.json) are provided on request, subject to the data owners' consent."
)


def names() -> dict:
    """Content of the private name mapping (raw folders and files behind the keys).

    Raises:
        SystemExit: If the mapping is not present (public checkout).
    """
    if not NAMES.exists():
        raise SystemExit(MISSING)
    return json.loads(NAMES.read_text(encoding="utf-8"))


def site_folder(site: str, mapping: dict = None) -> Path | None:
    """Folder that holds the campaign folders of a site (first set environment variable of the mapping), or None."""
    mapping = mapping or names()
    for env in mapping["sites"][site]["env"]:
        if tl_env.get(env):
            return Path(tl_env.require(env))
    return None


def recordings() -> dict:
    """``{key: {"site", "campaign", "path", "ref_date", "n_main_lanes"}}`` for all reachable files."""
    mapping = names()
    out = {}
    for campaign, c in mapping["campaigns"].items():
        if not c.get("used", True):
            continue
        base = site_folder(c["site"], mapping)
        if base is None:
            continue  # data location not given (no default: the raw data are not public)
        folder = base / c["folder"]
        if not folder.is_dir():
            continue
        for key, r in mapping["recordings"].items():
            path = folder / r["file"]
            if r["campaign"] == campaign and path.is_file():
                out[key] = {"site": c["site"], "campaign": campaign, "path": str(path), "ref_date": c["ref_date"],
                            "n_main_lanes": site_value(c["site"], "pos", "lanes", "n_main_lanes", 3)}  # fmt: skip
    return out


def site_name(site: str, direction: str) -> str:
    """Site file of a recording direction, e.g. ``site1_dir1`` (``inputs/private/sites``)."""
    return f"{site}_{DIRECTION_LABELS[direction]}"


def site_dict(site: str, direction: str) -> dict:
    """Nested config dict of the site file (its ``pipeline`` part); empty if there is none."""
    import copy

    import yaml

    path = SITES / f"{site_name(site, direction)}.yaml"
    if not path.exists():
        return {}
    return copy.deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")).get("pipeline", {}))


def site_value(site: str, direction: str, section: str, field: str, default=None):
    """One value of the site file (``section.field``), else ``default``."""
    return site_dict(site, direction).get(section, {}).get(field, default)


def label(key: str, direction: str = None) -> str:
    """Short label of a recording (and direction), e.g. ``site1b_r05 dir1``."""
    return key if direction is None else f"{key} {DIRECTION_LABELS[direction]}"


def load_recording(key: str, decimate: int = 3):
    """Raw GeoDataFrame of one recording (cached parquet, see the private reader).

    ``decimate`` keeps every n-th frame of the recording (default 3: 30 Hz -> 10 Hz), on the
    global frame grid so that all vehicles share the same timestamps (pairwise measures such as
    in-lane overtakings and conflicts compare vehicles at equal times); the provider data are
    already smoothed, M&P works on 10 Hz bins and all filter widths are in seconds.
    """
    import pandas as pd

    from common import raw_reader

    read_raw = raw_reader()
    info = recordings()[key]
    raw = read_raw(info["path"], ref_date=pd.Timestamp(info["ref_date"]), cache_dir=CACHE_ROOT / "raw")
    if decimate > 1:
        dt = float(raw.sort_values(["id", "time_sec"]).groupby("id")["time_sec"].diff().median())
        frame = (raw["time_sec"] / dt).round().astype("int64")
        raw = raw[frame % decimate == 0].sort_values(["id", "time_sec"])
    return raw
