# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""highD reader (ika, drone, Germany): one driving direction, road-aligned, with lane ground truth.

Main function: ``read_highd``.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.base import _road_frame, canonical_class

logger = logging.getLogger(__name__)

#: Time of frame 0 of recording 0: highD gives no absolute time, so a fixed date (the start of the recording year
#: 2017) keeps the timestamps reproducible; recording ``n`` starts ``n`` days later.
HIGHD_BASE_TIMESTAMP = pd.Timestamp("2017-01-01")


def read_highd(
    recording: int,
    source: Path | str,
    direction: int,
    base_timestamp: pd.Timestamp = HIGHD_BASE_TIMESTAMP,
) -> gpd.GeoDataFrame:
    """Read one driving direction of a highD recording (Krajewski et al. 2018), road-aligned.

    Positions are the bounding-box centres; ``pos_lon`` grows in the direction of travel and ``pos_lat`` to its left
    (direction 2: ``pos_lon = x``, ``pos_lat = -y``; direction 1: ``pos_lon = -x``, ``pos_lat = y``; both then
    shifted to start at 0). The time of frame ``k`` is ``base_timestamp + recording days + k / frameRate``, so
    recordings do not overlap in time.

    Args:
        recording: Recording number (1-60).
        source: The highD zip (read in place) or the folder containing ``data/``.
        direction: highD ``drivingDirection`` (1: upper half, moving to -x; 2: lower half, moving to +x).
        base_timestamp: Timestamp of frame 0 of recording 0 (highD gives none).

    Returns:
        Road-aligned ``RawFrame`` (``trajlab.typing.RawFrame``; columns as in "Common output" of
        ``docs/readers.md``) with ``lane_gt`` from highD's ``laneId`` and ``lane_provider``; ``attrs``
        ``recording``, ``direction``, ``frame_rate`` and ``n_lanes`` (from the lane markings).
    """
    src = Path(source)
    rm = _read_highd_csv(src, f"{int(recording):02d}_recordingMeta.csv").iloc[0]
    tm = _read_highd_csv(src, f"{int(recording):02d}_tracksMeta.csv").set_index("id")
    tr = _read_highd_csv(src, f"{int(recording):02d}_tracks.csv")
    tr = tr[tr["id"].isin(tm.index[tm["drivingDirection"] == direction])]
    sign = 1.0 if direction == 2 else -1.0
    xc = tr["x"].to_numpy() + tr["width"].to_numpy() / 2
    yc = tr["y"].to_numpy() + tr["height"].to_numpy() / 2
    lane = tr["laneId"].to_numpy()
    lo, hi = lane.min(), lane.max()
    gt = (hi - lane + 1) if direction == 2 else (lane - lo + 1)  # rightmost lane of the direction of travel = 1
    cls = tm.loc[tr["id"], "class"].to_numpy()
    df = pd.DataFrame(
        {
            C.ID: tr["id"].astype(np.int64).to_numpy(),
            C.TIME: base_timestamp
            + pd.Timedelta(days=int(recording))
            + pd.to_timedelta(tr["frame"].to_numpy() / float(rm["frameRate"]), unit="s"),
            C.POS_LON: sign * xc,
            C.POS_LAT: -sign * yc,
            C.CLASS: [canonical_class(c) for c in cls],
            C.CLASS_PROVIDER: cls,
            C.LENGTH: tr["width"].to_numpy(dtype=float),
            C.WIDTH: tr["height"].to_numpy(dtype=float),
            C.LANE_GT: gt.astype(np.int64),
            C.LANE_PROVIDER: lane.astype(np.int64),
        }
    )
    markings = rm["upperLaneMarkings"] if direction == 1 else rm["lowerLaneMarkings"]
    attrs = {
        "recording": int(recording),
        "direction": int(direction),
        "frame_rate": float(rm["frameRate"]),
        "n_lanes": len(str(markings).split(";")) - 1,
    }
    return _road_frame(df, "highD", attrs)


def _read_highd_csv(src: Path, name: str) -> pd.DataFrame:
    """Read one CSV of the highD ``data/`` folder (from the zip or the folder).

    Args:
        src: The highD zip or the folder containing ``data/``.
        name: File name inside ``data/``, e.g. ``"01_tracks.csv"``.

    Returns:
        The CSV as provided by highD (dataset columns and units).
    """
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            return pd.read_csv(io.BytesIO(z.read(f"data/{name}")))
    return pd.read_csv(src / "data" / name)
