# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION reader (road-aligned, 25 Hz; feet to metres, back point to centre).

Main function: ``read_i24motion``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import FT, _road_frame_unshifted

logger = logging.getLogger(__name__)

#: ``coarse_vehicle_class`` of I-24 MOTION v1.x (data documentation) -> (provider label, canonical class).
I24_CLASSES = {
    0: ("sedan", "Car"),
    1: ("midsize", "Car"),
    2: ("van", "Van"),
    3: ("pickup", "Car"),
    4: ("semi", "Truck"),
    5: ("truck", "Truck"),
}
#: Lateral offset (ft) added to ``direction * y_position``: puts the right edge of the widest ramp (≈ −120 ft
#: on the EB side) at ``pos_lat`` ≥ 0 with a fixed, data-independent shift.
I24_Y_OFFSET_FT = 130.0
#: Time zone of the I-24 MOTION site; ``datum`` is local time without time zone.
I24_TZ = "America/Chicago"
#: Feet per mile (mile markers ``mm`` [mi] <-> roadway ``x`` [ft]).
FT_PER_MILE = 5280.0


def read_i24motion(
    source: Path | str | pd.DataFrame,
    direction: int | None = None,
    x_origin_ft: float | None = None,
) -> gpd.GeoDataFrame:
    """Read one driving direction of an I-24 MOTION sample (Gloudemans et al. 2023), road-aligned, 25 Hz.

    ``source`` is a sample cut from the I-24 MOTION trajectory documents (parquet or DataFrame: one row per point
    with ``id`` (provider ObjectId), ``t`` (Unix s), ``x``, ``y`` (ft) and the document attributes ``direction``,
    ``length_ft``, ``width_ft``, ``height_ft``, ``coarse_class``, ``flags``, ``n_fragments``; optionally
    ``in_window`` and ``attrs["mm"]``, the mile-marker range of the sample).

    Coordinates: I-24 roadway coordinates are already road-aligned (``x`` along the median spline, MM 60 =
    316 800 ft; ``y`` perpendicular, negative EB, positive WB; data documentation v1.x). ``x_position`` is the
    *back centre* of the vehicle; the reader moves it to the vehicle centre (``+ direction * length / 2``), the
    reference of the other readers. ``pos_lon = direction * (x_centre - x_origin_ft) * 0.3048``, increasing with
    travel. ``pos_lat = (direction * y + I24_Y_OFFSET_FT) * 0.3048``: fixed offsets, not the data minimum, so that
    outliers do not shift the frame and seams stay at fixed positions. The source columns are kept as ``x_ft``,
    ``y_ft`` and ``mm`` (vehicle centre).

    ``id`` is an integer per provider document (``id_provider`` keeps the ObjectId); ``datum`` is local time
    (America/Chicago, timezone-naive). Provider lanes are not delivered (the documentation only gives lateral
    ranges); ``lane_gt`` is not set.

    Args:
        source: Parquet file of the sample, or the sample as a DataFrame (not modified).
        direction: +1 (EB) or -1 (WB); None: the only direction of the sample.
        x_origin_ft: ``x`` [ft] of ``pos_lon = 0``. None: the start of the sample's MM range in the direction of
            travel (``attrs["mm"]``, miles x 5280), else the extreme ``x`` of the data.

    Returns:
        Road-aligned ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of
        ``docs/readers.md``, geometry ``(pos_lon, pos_lat)`` without CRS). Further columns: ``id_provider``,
        ``height`` [m], the provider positions ``x_ft`` / ``y_ft`` [ft], the mile marker ``mm`` [mi],
        ``flags_provider``, ``n_fragments_provider`` and, if present in the sample, ``in_window``; ``attrs``
        ``coordinates = "road"``, ``source``, ``direction``, ``frame_rate = 25.0``, ``x_origin_ft`` [ft],
        ``y_offset_ft`` [ft] and ``n_lanes = 4``.

    Raises:
        ValueError: If ``direction`` is None and the sample holds both directions.
    """
    if isinstance(source, pd.DataFrame):
        df = source
    else:
        df = pd.read_parquet(source)
    attrs = dict(getattr(df, "attrs", {}) or {})
    if direction is None:
        dirs = df["direction"].dropna().unique()
        if len(dirs) != 1:
            raise ValueError(f"sample has directions {sorted(dirs)}; pass direction=+1 (EB) or -1 (WB)")
        direction = int(dirs[0])
    df = df[df["direction"] == direction].sort_values(["id", "t"]).drop_duplicates(["id", "t"])
    sign = float(direction)
    length_ft = df["length_ft"].to_numpy(dtype=float)
    x_c = df["x"].to_numpy(dtype=float) + sign * np.nan_to_num(length_ft) / 2.0
    if x_origin_ft is None:
        x_origin_ft = _i24_x_origin(x_c, direction, attrs.get("mm"))
    codes = pd.Series(df["coarse_class"].to_numpy(), index=df.index)
    ids, uniq = pd.factorize(df["id"], sort=True)
    out = pd.DataFrame(
        {
            C.ID: ids.astype(np.int64),
            "id_provider": df["id"].to_numpy(),
            C.TIME: pd.to_datetime(df["t"].to_numpy(), unit="s", utc=True).tz_convert(I24_TZ).tz_localize(None),
            C.POS_LON: sign * (x_c - x_origin_ft) * FT,
            C.POS_LAT: (sign * df["y"].to_numpy(dtype=float) + I24_Y_OFFSET_FT) * FT,
            C.CLASS: codes.map(lambda c: I24_CLASSES.get(int(c), ("", "Other"))[1]).to_numpy(),
            C.CLASS_PROVIDER: codes.map(lambda c: I24_CLASSES.get(int(c), (str(c), ""))[0]).to_numpy(),
            C.LENGTH: length_ft * FT,
            C.WIDTH: df["width_ft"].to_numpy(dtype=float) * FT,
            "height": df["height_ft"].to_numpy(dtype=float) * FT,
            "x_ft": df["x"].to_numpy(dtype=float),
            "y_ft": df["y"].to_numpy(dtype=float),
            "mm": x_c / FT_PER_MILE,
            "flags_provider": df["flags"].to_numpy() if "flags" in df else "",
            "n_fragments_provider": df["n_fragments"].to_numpy() if "n_fragments" in df else 1,
        }
    )
    if "in_window" in df:
        out["in_window"] = df["in_window"].to_numpy(dtype=bool)
    attrs = {
        "direction": direction,
        "frame_rate": 25.0,
        "x_origin_ft": float(x_origin_ft),
        "y_offset_ft": I24_Y_OFFSET_FT,
        "n_lanes": 4,
    }
    return _road_frame_unshifted(out, "I-24 MOTION", attrs)


def _i24_x_origin(x_c: np.ndarray, direction: int, mm: Sequence[float] | None) -> float:
    """Return the default ``x`` [ft] of ``pos_lon = 0``: the upstream end of the sample.

    Args:
        x_c: Vehicle-centre ``x`` per row [ft].
        direction: +1 (EB) or -1 (WB).
        mm: Mile-marker range of the sample [mi] (``attrs["mm"]``), or None.

    Returns:
        The start of ``mm`` in the direction of travel [ft], else the extreme ``x_c`` of the data.
    """
    if mm is not None:
        return (min(mm) if direction > 0 else max(mm)) * FT_PER_MILE
    return float(np.nanmin(x_c) if direction > 0 else np.nanmax(x_c))
