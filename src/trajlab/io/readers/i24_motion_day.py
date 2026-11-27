# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION day files and corridor: a time window of a day file, a fixed origin and the corridor's zones.

Main functions: ``read_i24motion_day`` (one time window of a provider day file into time-bucketed parquet files) and
``read_i24motion_corridor`` (a window or sample through ``read_i24motion``, with a fixed origin and the auxiliary-lane
zones of the corridor site files).

Coordinates (I-24 MOTION data documentation v1.x, section "Roadway coordinates"): ``x`` runs along a spline of the
median in feet, increasing eastbound, offset so that MM 60 is exactly 5280 x 60 = 316 800 ft; other mile markers are
approximately ``x / 5280``. ``y`` is perpendicular to it, negative on EB and positive on WB. ``x_position`` and
``y_position`` are the *back centre* of the vehicle.
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.config.loader import load_site
from trajlab.io.readers.base import FT
from trajlab.io.readers.i24_motion import FT_PER_MILE, I24_CLASSES, I24_TZ, I24_Y_OFFSET_FT, read_i24motion

logger = logging.getLogger(__name__)

__all__ = [
    "I24_ORDER_LAG_S",
    "I24_ORIGIN_MM",
    "I24_SITES",
    "WINDOW_COLUMNS",
    "compute_i24motion_mm",
    "compute_i24motion_pos_lon",
    "read_i24motion_zones",
    "read_i24motion_corridor",
    "read_i24motion_day",
    "read_i24motion_window",
]

#: Mile marker [mi] of ``pos_lon = 0`` per direction (+1 EB, -1 WB): the upstream end of the corridor in the
#: direction of travel, just outside the instrumented section (about MM 58.7-62.8, data documentation v1.x and the
#: ramp and landmark layer), so that every position of the corridor has ``pos_lon > 0`` and the origin does not
#: depend on the data read.
I24_ORIGIN_MM = {1: 58.5, -1: 63.0}
#: Site file of the corridor per direction (``trajlab/config/sites``): main lanes and auxiliary-lane zones.
I24_SITES = {1: "i24_eb", -1: "i24_wb"}
#: Default for ``read_i24motion_day(order_lag_s=...)`` [s]. The day files are not ordered by time: within one
#: direction, a document's ``first_timestamp`` lay up to 45 min (EB) and 26 min (WB) behind the largest
#: ``first_timestamp`` of the same direction written before it (INCEPTION v1.0, 2022-11-22, all 771 946 documents).
I24_ORDER_LAG_S = 3600.0

#: Separator of two documents in the day file: the provider writes the array with each document's closing brace at
#: the start of a line, so a brace at column 0 followed by a comma ends a document (nested objects are indented).
_SEPARATOR = re.compile(rb"\r?\n\}\s*,\s*\{")
#: Top-level scalars read before a document is parsed, to skip the documents outside the window.
_HEADER = re.compile(rb'"(first_timestamp|last_timestamp|direction)"\s*:\s*(-?[0-9][0-9.eE+-]*)')
#: Bytes read from the day file per step.
_CHUNK_BYTES = 64 << 20
#: Documents kept between two writes of the buckets (bounds the memory).
_FLUSH_DOCUMENTS = 5000
#: Name of the file that marks a complete window in ``out_dir`` (a leading underscore: parquet readers skip it).
_MANIFEST = "_window.json"
#: Columns of a bucket file: the sample format of ``read_i24motion``.
_BUCKET_COLUMNS = ("id", "t", "x", "y", "direction", "length_ft", "width_ft", "height_ft", "coarse_class", "flags",
                   "n_fragments", "in_window")  # fmt: skip


def read_i24motion_day(
    day_file: Path | str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    out_dir: Path | str,
    direction: int | None = None,
    margin_s: float = 30.0,
    bucket_s: float = 60.0,
    order_lag_s: float | None = I24_ORDER_LAG_S,
) -> Path:
    """Read one time window of an I-24 MOTION day file into time-bucketed parquet files (Gloudemans et al. 2023).

    The day file of INCEPTION v1.0 (e.g. ``11-22-2022.zip``, about 6 GB) holds a zip with one JSON array of about
    18 GB, one document per trajectory fragment. It is streamed without unpacking, with the standard library only:
    the documents are split at the provider's layout (a closing brace at the start of a line), a document is parsed
    only if it overlaps the window, and reading stops once every later document must lie after the window.

    Kept: the documents of ``direction`` whose time span overlaps ``[start, end)``, with their points in
    ``[start - margin_s, end + margin_s)``. They are written to ``out_dir`` as one parquet file per ``bucket_s``
    (named after the local start time of the bucket, e.g. ``2022-11-22T07-30-00.parquet``; a fragment spanning
    buckets is split over them), in the sample format of ``read_i24motion`` with the column ``in_window`` (point in
    ``[start, end)``). ``_window.json`` in ``out_dir`` records the window and marks it complete; a second call with
    the same arguments returns at once.

    The file is not ordered by time. Reading stops when, in each direction read, the largest ``first_timestamp``
    seen exceeds ``end + order_lag_s``; on 2022-11-22 no document lay more than 45 min behind that maximum
    (``I24_ORDER_LAG_S``). ``order_lag_s=None`` reads the whole file.

    Args:
        day_file: The provider's day archive (zip with an inner zip holding the ``.json`` array), or the inner zip.
        start: Start of the window, local time (America/Chicago), e.g. ``"2022-11-22 07:30"``.
        end: End of the window (excluded), local time.
        out_dir: Folder for the bucket files; created if missing. It must be empty or hold the same window.
        direction: +1 (EB) or -1 (WB); None keeps both.
        margin_s: Time [s] kept before ``start`` and after ``end`` of the selected fragments, so that the
            kinematics and the lane tracking have context at the window ends.
        bucket_s: Length of a time bucket [s].
        order_lag_s: Largest delay [s] of a document behind the latest ``first_timestamp`` of its direction that the
            stop rule allows; None reads the whole file.

    Returns:
        ``out_dir``, the source for ``read_i24motion_corridor``.

    Raises:
        ValueError: If ``end`` is not after ``start``, ``direction`` is not +1, -1 or None, ``out_dir`` holds
            another window or bucket files without ``_window.json``, or a document of the day file cannot be parsed
            (the file is not in the provider's layout).
        FileNotFoundError: If ``day_file`` does not exist.
        ImportError: If ``pyarrow`` is not installed (extra ``readers``).
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as err:
        raise ImportError("read_i24motion_day writes parquet: pip install trajlab[readers] (pyarrow)") from err
    t0, t1 = _unix_s(start), _unix_s(end)
    if t1 <= t0:
        raise ValueError(f"the window must end after it starts, got {start!r} .. {end!r}")
    if direction not in (1, -1, None):
        raise ValueError(f"direction must be +1 (EB), -1 (WB) or None, got {direction!r}")
    out = Path(out_dir)
    window = {"day_file": Path(day_file).name, "start": str(pd.Timestamp(start)), "end": str(pd.Timestamp(end)),
              "direction": direction, "margin_s": margin_s, "bucket_s": bucket_s,
              "order_lag_s": order_lag_s}  # fmt: skip
    if _window_is_complete(out, window):
        return out
    if not Path(day_file).exists():
        raise FileNotFoundError(f"{day_file} not found: give the I-24 MOTION day archive, e.g. 11-22-2022.zip")
    out.mkdir(parents=True, exist_ok=True)
    stop_after = None if order_lag_s is None else t1 + order_lag_s
    latest = dict.fromkeys((1, -1) if direction is None else (direction,), -np.inf)
    buckets = _Buckets(out, bucket_s, pa, pq)
    n_read = n_kept = 0
    for raw in _iter_documents(Path(day_file)):
        n_read += 1
        head = {key.decode(): float(value) for key, value in _HEADER.findall(raw)}
        doc_direction = int(head.get("direction", 0))
        if doc_direction not in latest:
            continue
        latest[doc_direction] = max(latest[doc_direction], head.get("first_timestamp", -np.inf))
        if head.get("first_timestamp", np.inf) < t1 and head.get("last_timestamp", -np.inf) >= t0:
            buckets.add(_points(_parse(raw, n_read), t0, t1, margin_s))
            n_kept += 1
        if stop_after is not None and min(latest.values()) > stop_after:
            break
    buckets.close()
    manifest = {**window, "documents_read": n_read, "documents_kept": n_kept, "points": buckets.n_points,
                "files": buckets.names()}  # fmt: skip
    (out / _MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    logger.info("I-24 window %s .. %s: kept %d of %d documents read, %d points", start, end, n_kept, n_read,
                buckets.n_points)  # fmt: skip
    return out


def read_i24motion_corridor(
    source: Path | str | pd.DataFrame,
    direction: int | None = None,
    x_origin_ft: float | None = None,
) -> gpd.GeoDataFrame:
    """Read one direction of I-24 MOTION (Gloudemans et al. 2023) with a fixed origin and the corridor's zones.

    ``source`` is a folder written by ``read_i24motion_day``, a parquet file or a DataFrame in the sample format of
    ``read_i24motion``, which does the reading. Differences to it:

    * ``pos_lon`` starts at the fixed origin ``I24_ORIGIN_MM`` of the direction (miles x 5280 ft), the upstream end
      of the corridor, not at the data, so that the zones of the site files apply to every window;
    * the number of main lanes and the auxiliary-lane zones of the corridor site file (``I24_SITES``), converted to
      ``pos_lon`` with the same origin, are stored in ``attrs``; ``trajlab.site_config_from_attrs`` turns them into
      the site settings of a run.

    Args:
        source: Folder of ``read_i24motion_day``, parquet file of a sample, or the sample as a DataFrame (not
            modified).
        direction: +1 (EB) or -1 (WB); None: the only direction of the source.
        x_origin_ft: ``x`` [ft] of ``pos_lon = 0``. None: ``I24_ORIGIN_MM`` of the direction. With another origin the
            zones move with it.

    Returns:
        The ``RawFrame`` of ``read_i24motion`` with the further ``attrs`` ``site``, ``n_lanes`` (from the site file),
        ``auxiliary_lane_zones`` (dicts of ``AuxLaneZone``) and, for a folder of ``read_i24motion_day``, ``window``
        (its ``_window.json``).

    Raises:
        ValueError: If ``direction`` is None and the source holds both directions, or a folder holds no parquet
            file.
    """
    df, window = _read_source(source)
    if direction is None:
        dirs = df["direction"].dropna().unique()
        if len(dirs) != 1:
            raise ValueError(f"sample has directions {sorted(dirs)}; pass direction=+1 (EB) or -1 (WB)")
        direction = int(dirs[0])
    if x_origin_ft is None:
        x_origin_ft = I24_ORIGIN_MM[direction] * FT_PER_MILE
    raw = read_i24motion(df, direction=direction, x_origin_ft=x_origin_ft)
    zones = read_i24motion_zones(direction, x_origin_ft=x_origin_ft)
    raw.attrs.update(
        {
            "site": I24_SITES[direction],
            "n_lanes": int(load_site(I24_SITES[direction])["pipeline"]["lanes"]["n_main_lanes"]),
            "auxiliary_lane_zones": zones[["lon_start", "lon_end", "kind"]].to_dict("records"),
        }
    )
    if window is not None:
        raw.attrs["window"] = window
    return raw


def read_i24motion_zones(direction: int, *, x_origin_ft: float | None = None) -> pd.DataFrame:
    """Return the auxiliary-lane zones of the I-24 MOTION corridor in one direction, in mile markers and ``pos_lon``.

    The zones of the site file (``I24_SITES``; ``zone_mm``, ``visible_from_mm``, ``lane_end_mm`` in miles, in the
    direction of travel) are converted with ``compute_i24motion_pos_lon``.

    Args:
        direction: +1 (EB) or -1 (WB).
        x_origin_ft: ``x`` [ft] of ``pos_lon = 0``; None: ``I24_ORIGIN_MM`` of the direction.

    Returns:
        One row per zone, in the order of the site file: ``name``, ``kind`` (an ``AuxLaneZone`` kind), ``mm_start``,
        ``mm_end`` [mi] (``zone_mm``, upstream end first), ``lon_start``, ``lon_end`` [m] (``lon_start <
        lon_end``), ``visible_from_lon`` and ``lane_end_lon`` [m] (NaN where the site file has no such key).

    Raises:
        KeyError: If ``direction`` is not +1 or -1.
    """
    if direction not in I24_SITES:
        raise KeyError(f"direction must be +1 (EB) or -1 (WB), got {direction!r}")
    rows = []
    for zone in load_site(I24_SITES[direction]).get("zones", []):
        mm_start, mm_end = (float(v) for v in zone["zone_mm"])
        ends_mm = np.array([mm_start, mm_end])
        lon = sorted(np.atleast_1d(compute_i24motion_pos_lon(ends_mm, direction, x_origin_ft=x_origin_ft)))
        rows.append(
            {
                "name": zone["name"],
                "kind": zone["kind"],
                "mm_start": mm_start,
                "mm_end": mm_end,
                "lon_start": float(lon[0]),
                "lon_end": float(lon[1]),
                "visible_from_lon": _pos_lon_or_nan(zone.get("visible_from_mm"), direction, x_origin_ft),
                "lane_end_lon": _pos_lon_or_nan(zone.get("lane_end_mm"), direction, x_origin_ft),
            }
        )
    columns = ["name", "kind", "mm_start", "mm_end", "lon_start", "lon_end", "visible_from_lon", "lane_end_lon"]
    return pd.DataFrame(rows, columns=columns)


def compute_i24motion_pos_lon(
    mm: float | np.ndarray, direction: int, *, x_origin_ft: float | None = None
) -> np.ndarray:
    """Convert I-24 MOTION mile markers to ``pos_lon`` of ``read_i24motion_corridor``.

    ``pos_lon = direction * (mm * 5280 - x_origin_ft) * 0.3048``, with MM 60 = 316 800 ft (data documentation v1.x).

    Args:
        mm: Mile marker(s) [mi].
        direction: +1 (EB) or -1 (WB).
        x_origin_ft: ``x`` [ft] of ``pos_lon = 0``; None: ``I24_ORIGIN_MM`` of the direction.

    Returns:
        ``pos_lon`` [m], an array of the shape of ``mm`` (0-d for a scalar).
    """
    origin = I24_ORIGIN_MM[direction] * FT_PER_MILE if x_origin_ft is None else x_origin_ft
    return direction * (np.asarray(mm, dtype=float) * FT_PER_MILE - origin) * FT


def compute_i24motion_mm(
    pos_lon: float | np.ndarray | pd.Series, direction: int, *, x_origin_ft: float | None = None
) -> np.ndarray:
    """Convert ``pos_lon`` of ``read_i24motion_corridor`` back to mile markers (``compute_i24motion_pos_lon`` inverted).

    Args:
        pos_lon: Longitudinal position(s) [m].
        direction: +1 (EB) or -1 (WB).
        x_origin_ft: ``x`` [ft] of ``pos_lon = 0``; None: ``I24_ORIGIN_MM`` of the direction.

    Returns:
        Mile marker(s) [mi], an array of the shape of ``pos_lon`` (0-d for a scalar).
    """
    origin = I24_ORIGIN_MM[direction] * FT_PER_MILE if x_origin_ft is None else x_origin_ft
    return (origin + direction * np.asarray(pos_lon, dtype=float) / FT) / FT_PER_MILE


#: Columns of ``read_i24motion_window``: the columns of ``read_i24motion`` that the preparation, the stitching and the
#: pipeline read.
WINDOW_COLUMNS = (C.ID, C.TIME, C.POS_LON, C.POS_LAT, C.CLASS, C.LENGTH, C.WIDTH, "height", "y_ft", "in_window")


def read_i24motion_window(folder: Path | str, direction: int) -> pd.DataFrame:
    """Read a window of ``read_i24motion_day`` for the stitching: one direction, ``WINDOW_COLUMNS``, no geometry.

    The rows and values of these columns are those of ``read_i24motion_corridor`` (same conversions, same order):
    the bucket files are read with a filter on the direction and only the source columns that the conversion
    needs; the class names come from a lookup per class code instead of per row.

    Args:
        folder: Folder of ``read_i24motion_day``.
        direction: +1 (EB) or -1 (WB).

    Returns:
        The positions of ``direction`` with ``WINDOW_COLUMNS`` and the ``attrs`` of ``read_i24motion_corridor``.

    Raises:
        ValueError: If the folder holds no parquet file.
        ImportError: If ``pyarrow`` is not installed (extra ``readers``).
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as err:
        raise ImportError("read_i24motion_window reads parquet: pip install trajlab[readers] (pyarrow)") from err
    path = Path(folder)
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise ValueError(f"{path} holds no parquet file: write a window into it with read_i24motion_day")
    cols = ["id", "t", "x", "y", "direction", "length_ft", "width_ft", "height_ft", "coarse_class", "in_window"]
    parts = [pq.read_table(f, columns=cols, filters=[("direction", "==", direction)]).to_pandas() for f in files]
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values(["id", "t"]).drop_duplicates(["id", "t"])
    sign = float(direction)
    x_origin_ft = I24_ORIGIN_MM[direction] * FT_PER_MILE
    length_ft = df["length_ft"].to_numpy(dtype=float)
    x_c = df["x"].to_numpy(dtype=float) + sign * np.nan_to_num(length_ft) / 2.0
    codes = df["coarse_class"].to_numpy()
    names = {c: I24_CLASSES.get(int(c), ("", "Other"))[1] for c in pd.unique(codes)}
    ids, _ = pd.factorize(df["id"], sort=True)
    out = pd.DataFrame(
        {
            C.ID: ids.astype(np.int64),
            C.TIME: pd.to_datetime(df["t"].to_numpy(), unit="s", utc=True).tz_convert(I24_TZ).tz_localize(None),
            C.POS_LON: sign * (x_c - x_origin_ft) * FT,
            C.POS_LAT: (sign * df["y"].to_numpy(dtype=float) + I24_Y_OFFSET_FT) * FT,
            C.CLASS: pd.Series(codes).map(names).to_numpy(),
            C.LENGTH: length_ft * FT,
            C.WIDTH: df["width_ft"].to_numpy(dtype=float) * FT,
            "height": df["height_ft"].to_numpy(dtype=float) * FT,
            "y_ft": df["y"].to_numpy(dtype=float),
            "in_window": df["in_window"].to_numpy(dtype=bool),
        }
    )
    out = out.sort_values([C.ID, C.TIME]).reset_index(drop=True)
    zones = read_i24motion_zones(direction, x_origin_ft=x_origin_ft)
    manifest = path / "_window.json"
    out.attrs = {
        "coordinates": "road",
        "source": "I-24 MOTION",
        "direction": direction,
        "frame_rate": 25.0,
        "x_origin_ft": float(x_origin_ft),
        "y_offset_ft": I24_Y_OFFSET_FT,
        "n_lanes": int(load_site(I24_SITES[direction])["pipeline"]["lanes"]["n_main_lanes"]),
        "site": I24_SITES[direction],
        "auxiliary_lane_zones": zones[["lon_start", "lon_end", "kind"]].to_dict("records"),
        **({"window": json.loads(manifest.read_text(encoding="utf-8"))} if manifest.exists() else {}),
    }
    return out


def _pos_lon_or_nan(mm: float | None, direction: int, x_origin_ft: float | None) -> float:
    """Return ``compute_i24motion_pos_lon`` of one mile marker, NaN for None."""
    if mm is None:
        return float("nan")
    return float(compute_i24motion_pos_lon(float(mm), direction, x_origin_ft=x_origin_ft))


def _read_source(source: Path | str | pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Return the sample rows of a DataFrame, a parquet file or a folder of ``read_i24motion_day``, and its window.

    Raises:
        ValueError: If a folder holds no parquet file.
    """
    if isinstance(source, pd.DataFrame):
        return source, None
    path = Path(source)
    if not path.is_dir():
        return pd.read_parquet(path), None
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise ValueError(f"{path} holds no parquet file: write a window into it with read_i24motion_day")
    manifest = path / _MANIFEST
    window = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True), window


def _unix_s(local: str | pd.Timestamp) -> float:
    """Return a local I-24 time (America/Chicago; naive or with time zone) as Unix seconds."""
    ts = pd.Timestamp(local)
    ts = ts.tz_localize(I24_TZ) if ts.tzinfo is None else ts
    return float(ts.timestamp())


def _window_is_complete(out: Path, window: dict[str, Any]) -> bool:
    """Return whether ``out`` already holds ``window``.

    Raises:
        ValueError: If ``out`` holds another window, or parquet files without ``_window.json`` (an interrupted run).
    """
    manifest = out / _MANIFEST
    if manifest.exists():
        held = json.loads(manifest.read_text(encoding="utf-8"))
        if {k: held.get(k) for k in window} == window:
            return True
        raise ValueError(f"{out} holds another window ({held['start']} .. {held['end']}): choose another out_dir")
    if out.is_dir() and any(out.glob("*.parquet")):
        raise ValueError(f"{out} holds parquet files but no {_MANIFEST} (interrupted?): empty it or choose another")
    return False


def _iter_documents(day_file: Path) -> Iterator[bytes]:
    """Yield the bytes of each document of the JSON array inside the (nested) day archive, braces restored."""
    with zipfile.ZipFile(day_file) as outer:
        inner_zip = next((n for n in outer.namelist() if n.endswith(".zip")), None)
        if inner_zip is None:
            yield from _split_documents(outer)
            return
        with outer.open(inner_zip) as inner_file, zipfile.ZipFile(inner_file) as inner:
            yield from _split_documents(inner)


def _split_documents(archive: zipfile.ZipFile) -> Iterator[bytes]:
    """Yield the documents of the day's ``.json`` member of ``archive`` (not the tutorial excerpt), read in chunks."""
    name = next(n for n in archive.namelist() if n.endswith(".json") and "tutorial" not in n)
    rest = b""
    with archive.open(name) as f:
        while chunk := f.read(_CHUNK_BYTES):
            parts = _SEPARATOR.split(rest + chunk)
            rest = parts.pop()
            for part in parts:
                yield _restore_braces(part)
    if rest.strip().strip(b"[]").strip():
        yield _restore_braces(rest)


def _restore_braces(part: bytes) -> bytes:
    """Return one document with the braces the separator removed, without the brackets of the array."""
    part = part.strip()
    if part.startswith(b"["):
        part = part[1:].lstrip()
    if part.endswith(b"]"):
        part = part[:-1].rstrip()
    if not part.startswith(b"{"):
        part = b"{" + part
    if not part.endswith(b"}"):
        part = part + b"}"
    return part


def _parse(raw: bytes, number: int) -> dict[str, Any]:
    """Parse one document.

    Raises:
        ValueError: If the bytes are not one JSON object (the day file is not in the provider's layout).
    """
    try:
        doc: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as err:
        raise ValueError(
            f"document {number} of the day file is not one JSON object ({err}); read_i24motion_day expects the "
            "provider's layout of INCEPTION v1.0 (one document per array element, closing brace at the line start)"
        ) from err
    return doc


def _points(doc: dict[str, Any], t0: float, t1: float, margin_s: float) -> dict[str, np.ndarray]:
    """Return the points of one document inside ``[t0 - margin_s, t1 + margin_s)`` in the bucket columns."""
    t = np.asarray(doc["timestamp"], dtype=float)
    keep = (t >= t0 - margin_s) & (t < t1 + margin_s)
    n = int(keep.sum())
    t = t[keep]

    def attribute(key: str) -> float:
        value = doc.get(key)
        return float("nan") if value is None else float(value)

    return {
        "id": np.full(n, doc["_id"]["$oid"], dtype=object),
        "t": t,
        "x": np.asarray(doc["x_position"], dtype=float)[keep],
        "y": np.asarray(doc["y_position"], dtype=float)[keep],
        "direction": np.full(n, int(doc.get("direction", 0)), dtype=np.int8),
        "length_ft": np.full(n, attribute("length")),
        "width_ft": np.full(n, attribute("width")),
        "height_ft": np.full(n, attribute("height")),
        "coarse_class": np.full(n, int(doc.get("coarse_vehicle_class", -1)), dtype=np.int16),
        "flags": np.full(n, "|".join(doc.get("flags") or []), dtype=object),
        "n_fragments": np.full(n, len(doc.get("fragment_ids") or []), dtype=np.int32),
        "in_window": (t >= t0) & (t < t1),
    }


class _Buckets:
    """Parquet writers of the time buckets of one window; points are collected and written in batches.

    Each writer is opened when its bucket gets its first points.

    Args:
        out: Folder of the bucket files.
        bucket_s: Length of a bucket [s].
        pa: The ``pyarrow`` module.
        pq: The ``pyarrow.parquet`` module.
    """

    def __init__(self, out: Path, bucket_s: float, pa: Any, pq: Any) -> None:  # Any: the pyarrow modules
        self.out, self.bucket_s, self.pa, self.pq = out, bucket_s, pa, pq
        self.pending: dict[int, list[dict[str, np.ndarray]]] = {}
        self.writers: dict[int, Any] = {}
        self.n_points = 0
        self.n_docs = 0

    def add(self, points: dict[str, np.ndarray]) -> None:
        """Collect the points of one document, split by bucket; write all buckets every ``_FLUSH_DOCUMENTS``.

        Args:
            points: Column -> values of the document's points, with ``t`` [s].
        """
        bucket = np.floor(points["t"] / self.bucket_s).astype(np.int64)  # aligned to the clock
        for b in np.unique(bucket):
            sel = bucket == b
            self.pending.setdefault(int(b), []).append({k: v[sel] for k, v in points.items()})
        self.n_points += len(bucket)
        self.n_docs += 1
        if self.n_docs % _FLUSH_DOCUMENTS == 0:
            self.flush()

    def flush(self) -> None:
        """Write the collected points as one row group per bucket."""
        for b, parts in self.pending.items():
            table = self.pa.table({k: np.concatenate([p[k] for p in parts]) for k in _BUCKET_COLUMNS})
            if b not in self.writers:
                self.writers[b] = self.pq.ParquetWriter(self.out / self._name(b), table.schema, compression="zstd")
            self.writers[b].write_table(table)
        self.pending = {}

    def close(self) -> None:
        """Write the rest and close all files."""
        self.flush()
        for writer in self.writers.values():
            writer.close()

    def names(self) -> list[str]:
        """Return the file names written, in time order.

        Returns:
            The names of the bucket files.
        """
        return [self._name(b) for b in sorted(self.writers)]

    def _name(self, bucket: int) -> str:
        """Return the file name of a bucket: its local start time."""
        start = pd.Timestamp(bucket * self.bucket_s, unit="s", tz="UTC").tz_convert(I24_TZ)
        return start.strftime("%Y-%m-%dT%H-%M-%S") + ".parquet"
