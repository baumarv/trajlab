# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""DLR Highway Traffic reader (A39; planar UTM 32N, 20 Hz).

Main functions: ``dlrht_files`` and ``read_dlrht``.
"""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import _planar_frame

logger = logging.getLogger(__name__)

DLRHT_CRS = "EPSG:32632"
#: DLR HT class (suffix of the ``classifications_*`` columns) -> canonical class.
DLRHT_CLASSES = {"car": "Car", "van": "Van", "truck": "Truck", "motorbike": "Motorcycle", "bicycle": "Other",
                 "pedestrian": "Other"}  # fmt: skip


def dlrht_files(source: Path | str) -> list[str]:
    """List the trajectory CSV files (5 min each) of the DLR HT dataset.

    Args:
        source: The dataset zip or the extracted folder.

    Returns:
        Sorted names: member names inside the zip (``.../trajectories/...csv``), or paths of the
        ``trajectories_*.csv`` files below the folder.
    """
    src = Path(source)
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            return sorted(n for n in z.namelist() if "/trajectories/" in n and n.endswith(".csv"))
    return sorted(str(p) for p in src.rglob("trajectories_*.csv"))


def read_dlrht(
    source: Path | str, files: str | Sequence[str], bbox: tuple[float, float, float, float] | None = None
) -> gpd.GeoDataFrame:
    """Read the DLR Highway Traffic dataset (A39, 59 roadside poles with 118 cameras; 20 Hz), planar UTM 32N.

    Args:
        source: The dataset zip (read in place) or the extracted folder.
        files: One or more trajectory CSV names (``dlrht_files``), concatenated in time.
        bbox: Optional ``(min_easting, min_northing, max_easting, max_northing)`` crop [m]: the corridor is several
            kilometres long and curved, so a reference line usually needs a section of it.

    Returns:
        Planar ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of ``docs/readers.md``) in
        EPSG:32632, ``datum`` timezone-naive UTC, ``class`` the class with the highest probability of the
        ``classifications_*`` columns (mapped by ``DLRHT_CLASSES``), ``length`` / ``width`` from the dimensions;
        further columns ``utm_x`` / ``utm_y`` [m]. Duplicate ``(id, datum)`` rows are dropped; the dataset's
        velocities and accelerations are not used. ``attrs["frame_rate"] = 20.0``.
    """
    src = Path(source)
    files = [files] if isinstance(files, str) else list(files)
    df = pd.concat([_read_dlrht_csv(src, f) for f in files], ignore_index=True)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        df = df[df["center_easting"].between(x0, x1) & df["center_northing"].between(y0, y1)]
    ccols = [c for c in df.columns if c.startswith("classifications_")]
    # pandas-stubs type the labels of idxmax as int; here they are the column names (str)
    raw_cls = df[ccols].idxmax(axis=1).str.replace("classifications_", "", regex=False)  # type: ignore[misc]
    t = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601").dt.tz_localize(None)
    out = pd.DataFrame(
        {
            C.ID: df["id"].astype(np.int64).to_numpy(),
            C.TIME: t.to_numpy(),
            C.UTM_X: df["center_easting"].to_numpy(dtype=float),
            C.UTM_Y: df["center_northing"].to_numpy(dtype=float),
            C.CLASS: [DLRHT_CLASSES.get(c, "Other") for c in raw_cls],
            C.CLASS_PROVIDER: raw_cls.to_numpy(),
            C.LENGTH: df["dimension_length"].to_numpy(dtype=float),
            C.WIDTH: df["dimension_width"].to_numpy(dtype=float),
        }
    ).drop_duplicates([C.ID, C.TIME])
    x, y = out[C.UTM_X].to_numpy(), out[C.UTM_Y].to_numpy()
    return _planar_frame(out, x, y, "DLR HT", crs=DLRHT_CRS, attrs={"frame_rate": 20.0})


def _read_dlrht_csv(src: Path, name: str) -> pd.DataFrame:
    """Read the needed columns of one trajectory CSV (from the zip or the folder).

    Args:
        src: The dataset zip or the extracted folder.
        name: Member name in the zip, or path of the CSV in the folder.

    Returns:
        The position, dimension and ``classifications_*`` columns of the file, as in the dataset.
    """
    cols = ["timestamp", "id", "center_easting", "center_northing", "dimension_length", "dimension_width"]
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            raw = z.read(name)
        head = pd.read_csv(io.BytesIO(raw), nrows=0).columns
        return pd.read_csv(io.BytesIO(raw), usecols=cols + [c for c in head if c.startswith("classifications_")])
    head = pd.read_csv(name, nrows=0).columns
    return pd.read_csv(name, usecols=cols + [c for c in head if c.startswith("classifications_")])
