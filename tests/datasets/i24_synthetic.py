# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""A synthetic I-24 MOTION day file for the tests: provider format, few vehicles, no recorded data.

The documents have the fields and units of INCEPTION v1.0 (I-24 MOTION data documentation v1.x): ``x_position`` and
``y_position`` in feet at the back centre of the vehicle, ``timestamp`` in Unix seconds at 25 Hz, MM 60 = 316 800 ft,
``y`` positive westbound. The archive is nested like the provider's (a zip in a zip holding one JSON array whose
documents close with a brace at the start of a line), and the documents are not written in time order.

Westbound, between MM 59.45 and 59.05:

* four main lanes (provider lanes 1-4 from the median, ``|y|`` = ``LANE_Y_FT``, near the lane centres of the shipped
  westbound table there);
* the Bell Road on-ramp (zone ``wb_BR_on`` of the site file ``i24_wb``, MM 59.30-59.18): the ramp roadway converges
  on the acceleration lane from MM 59.355 to the gore at 59.30, the vehicles merge into lane 1 (provider lane 4)
  between MM 59.25 and 59.19;
* cameras that hand over at ``HANDOVER_MM``: within the section of one camera the lateral positions of all lanes
  drift together by ``2 * DRIFT_M`` along the road and step back where the next camera takes over (the saw-tooth of
  the provider's lateral error);
* every third main-lane vehicle split into two fragments at the hand-over MM 59.25, with a gap of 0.4 s;
* one main-lane vehicle delivered twice (``DUPLICATE_VEHICLE``): a second document with the same times, positions
  within a few centimetres and the same dimensions, 0.5 s shorter at both ends;
* two documents of the westbound direction on the eastbound side of the median (the other carriageway).

Eastbound: a few vehicles in lane 2, so that a file holds both directions.

The ObjectId of a document carries its vehicle (``vehicle_of``): first eight hex digits the vehicle, next two the
fragment.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.io.readers.i24_motion_day import read_i24motion_corridor, read_i24motion_day

#: Window of the tests, local time: the westbound vehicles enter over its two minutes.
START, END = "2022-11-22 07:30", "2022-11-22 07:32"
#: 2022-11-22 07:30:00 America/Chicago [Unix s].
T0_UNIX = 1669123800.0
FT_PER_MILE = 5280.0
FT = 0.3048
FPS = 25.0
SPEED_FT_S = 80.0
#: Provider lateral position [ft] of the lane centres from the median, provider lanes 1 (HOV) to 4.
LANE_Y_FT = (15.0, 26.7, 38.4, 50.0)
#: Provider lateral position [ft] of the acceleration lane, and how far right of it the ramp roadway starts.
RAMP_Y_FT = 61.5
RAMP_ROADWAY_FT = 25.0
#: Westbound road stretch [mi] (travel towards lower mile markers).
MM_UPSTREAM, MM_DOWNSTREAM = 59.45, 59.05
#: Camera hand-overs [mi]: the saw-tooth steps back here; the split fragments end at ``SPLIT_MM``.
HANDOVER_MM = (59.35, 59.25, 59.15)
SPLIT_MM = 59.25
#: Lateral error [m] of a camera at its upstream and downstream end (-DRIFT_M to +DRIFT_M): a step of 2 * DRIFT_M.
DRIFT_M = 0.4
#: Ramp: start of the ramp roadway, gore, merge from the acceleration lane into lane 1 [mi].
RAMP_START_MM, RAMP_GORE_MM, MERGE_FROM_MM, MERGE_TO_MM = 59.355, 59.30, 59.25, 59.19
#: Vehicle numbers of the groups (first eight hex digits of the ObjectId).
RAMP_VEHICLES_FROM, OTHER_CARRIAGEWAY_FROM, EASTBOUND_FROM = 1000, 2000, 3000
#: The main-lane vehicle delivered twice.
DUPLICATE_VEHICLE = 4
#: Gap between the two fragments of a split vehicle [frames].
SPLIT_GAP_FRAMES = 10


def documents(minutes: float = 2.0, per_lane_per_minute: int = 8, ramp_vehicles: int = 12, seed: int = 0) -> list[dict]:
    """Return the documents of the synthetic day, in file order (not sorted by time).

    Args:
        minutes: Time over which the westbound vehicles enter, from ``T0_UNIX``.
        per_lane_per_minute: Westbound main-lane vehicles entering per lane and minute.
        ramp_vehicles: Westbound vehicles from the on-ramp.
        seed: Seed of the position noise, the vehicle lengths and the file order.

    Returns:
        Provider documents (dicts).
    """
    rng = np.random.default_rng(seed)
    docs = []
    n_main = int(round(minutes * per_lane_per_minute))
    vehicle = 0
    for lane_index, y in enumerate(LANE_Y_FT):
        for k in range(n_main):
            enter = T0_UNIX + (k + lane_index / len(LANE_Y_FT)) * 60.0 / per_lane_per_minute
            track = _track(enter, MM_UPSTREAM, MM_DOWNSTREAM, -1, _constant(y), rng)
            if (k + lane_index) % 3 == 0 and vehicle != DUPLICATE_VEHICLE:
                docs += _fragments(track, vehicle, rng)
            else:
                docs.append(_document(track, vehicle, 0, rng))
            if vehicle == DUPLICATE_VEHICLE:
                docs.append(_document(_second_view(track, rng), vehicle, 9, rng))
            vehicle += 1
    for k in range(ramp_vehicles):
        enter = T0_UNIX + 3.0 + k * 60.0 * minutes / max(ramp_vehicles, 1)
        track = _track(enter, RAMP_START_MM, MM_DOWNSTREAM, -1, _merge_profile, rng)
        docs.append(_document(track, RAMP_VEHICLES_FROM + k, 0, rng))
    for k in range(2):
        track = _track(T0_UNIX + 11.0 + 40.0 * k, MM_UPSTREAM, MM_DOWNSTREAM, -1, _constant(-LANE_Y_FT[1]), rng)
        docs.append(_document(track, OTHER_CARRIAGEWAY_FROM + k, 0, rng))
    for k in range(3):
        track = _track(T0_UNIX + 20.0 * k, MM_DOWNSTREAM, MM_UPSTREAM, 1, _constant(LANE_Y_FT[1]), rng)
        docs.append(_document(track, EASTBOUND_FROM + k, 0, rng))
    order = rng.permutation(len(docs))
    return [docs[i] for i in order]


def write_day_archive(path: Path, docs: list[dict]) -> Path:
    """Write ``docs`` as a provider day archive: ``<path>`` (zip) / ``<day>/<id>__post2.zip`` / ``<id>__post2.json``.

    Args:
        path: The archive to write.
        docs: Provider documents.

    Returns:
        ``path``.
    """
    body = "[" + ",".join(json.dumps(d, indent=2) for d in docs) + "]"
    inner = path.with_suffix(".inner.zip")
    with zipfile.ZipFile(inner, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("synthetic__post2.json", body)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(inner, "11-22-2022/synthetic__post2.zip")
        z.writestr("11-22-2022/README_(INCEPTION).txt", "synthetic test archive, no recorded data\n")
    inner.unlink()
    return path


def write_window(folder: Path, start: str = START, end: str = END, direction: int = -1) -> Path:
    """Write the synthetic day archive into ``folder`` and read one window of it with ``read_i24motion_day``.

    Args:
        folder: An empty folder; the archive and the window folder ``window`` are written into it.
        start: Start of the window, local time.
        end: End of the window (excluded), local time.
        direction: +1 (EB) or -1 (WB).

    Returns:
        The window folder.
    """
    archive = write_day_archive(folder / "11-22-2022.zip", documents())
    return read_i24motion_day(archive, start, end, out_dir=folder / "window", direction=direction)


def vehicles(window: Path, direction: int = -1) -> pd.Series:
    """Return the synthetic vehicle number of every fragment ``id`` of a window (``read_i24motion_window`` ids).

    Args:
        window: Folder of ``read_i24motion_day``.
        direction: +1 (EB) or -1 (WB).

    Returns:
        Vehicle number per fragment id.
    """
    raw = read_i24motion_corridor(window, direction)
    return raw.groupby(C.ID)["id_provider"].first().map(vehicle_of)


def vehicle_of(oid: str) -> int:
    """Return the vehicle number carried by the ObjectId of a synthetic document."""
    return int(oid[:8], 16)


def lane_pos_lat(provider_y_ft: float) -> float:
    """Return ``pos_lat`` [m] of a westbound provider lateral position without camera error (``read_i24motion``)."""
    return (130.0 - provider_y_ft) * FT


def lateral_error_m(mm: np.ndarray) -> np.ndarray:
    """Return the camera's lateral error [m] in ``pos_lat`` at the vehicle centre's mile marker (the saw-tooth).

    Westbound, a camera sees its section from the upstream end (higher MM) to the next hand-over; its error rises
    linearly from ``-DRIFT_M`` to ``+DRIFT_M`` over that section.
    """
    bounds = np.r_[MM_UPSTREAM, HANDOVER_MM, MM_DOWNSTREAM]
    k = np.clip(np.searchsorted(-bounds, -mm, side="right"), 1, len(bounds) - 1)
    upper, lower = bounds[k - 1], bounds[k]
    return -DRIFT_M + 2.0 * DRIFT_M * (upper - mm) / (upper - lower)


def _constant(y_ft: float) -> Callable[[np.ndarray], np.ndarray]:
    """Return a lateral profile at a constant ``|y|`` [ft]."""
    return lambda mm: np.full_like(mm, y_ft)


def _merge_profile(mm: np.ndarray) -> np.ndarray:
    """Return ``|y|`` [ft] of a ramp vehicle: ramp roadway to the gore, acceleration lane, merge into lane 1."""
    converge = np.clip((mm - RAMP_GORE_MM) / (RAMP_START_MM - RAMP_GORE_MM), 0.0, 1.0)
    merge = np.clip((MERGE_FROM_MM - mm) / (MERGE_FROM_MM - MERGE_TO_MM), 0.0, 1.0)
    return RAMP_Y_FT + converge * RAMP_ROADWAY_FT + merge * (LANE_Y_FT[3] - RAMP_Y_FT)


def _track(
    enter: float, mm_from: float, mm_to: float, direction: int, lateral: Callable[[np.ndarray], np.ndarray], rng
) -> dict:
    """Return the times and back-centre positions of one vehicle driving from ``mm_from`` to ``mm_to``.

    Westbound positions carry the camera's lateral error at the vehicle centre (``lateral_error_m``).
    """
    length_ft = float(rng.choice([15.0, 16.5, 18.0, 55.0], p=[0.35, 0.35, 0.2, 0.1]))
    n = int(abs(mm_to - mm_from) * FT_PER_MILE / SPEED_FT_S * FPS)
    t = enter + np.arange(n) / FPS
    x = mm_from * FT_PER_MILE + direction * SPEED_FT_S * (t - enter)
    centre_mm = (x + direction * length_ft / 2.0) / FT_PER_MILE
    y = -direction * lateral(centre_mm)
    if direction < 0:  # pos_lat = (130 - y) * FT westbound: an error of +e m in pos_lat is -e / FT in y
        y = y - lateral_error_m(centre_mm) / FT
    return {"t": t, "x": x + rng.normal(0.0, 0.2, n), "y": y + rng.normal(0.0, 0.3, n), "length": length_ft,
            "direction": direction, "centre_mm": centre_mm}  # fmt: skip


def _fragments(track: dict, vehicle: int, rng) -> list[dict]:
    """Split a track at ``SPLIT_MM`` (vehicle centre) into two documents with a gap of ``SPLIT_GAP_FRAMES``."""
    cut = int(np.argmin(np.abs(track["centre_mm"] - SPLIT_MM)))
    head = {**track, **{k: track[k][:cut] for k in ("t", "x", "y")}}
    tail = {**track, **{k: track[k][cut + SPLIT_GAP_FRAMES :] for k in ("t", "x", "y")}}
    return [_document(head, vehicle, 0, rng), _document(tail, vehicle, 1, rng)]


def _second_view(track: dict, rng) -> dict:
    """Return a second delivery of a track: same times without 0.5 s at both ends, positions within a few cm."""
    keep = slice(12, -12)
    n = len(track["t"][keep])
    return {**track, "t": track["t"][keep], "x": track["x"][keep] + rng.normal(0.0, 0.1, n),
            "y": track["y"][keep] + rng.normal(0.0, 0.1, n)}  # fmt: skip


def _document(track: dict, vehicle: int, fragment: int, rng) -> dict:
    """Return one provider document of a track; its ObjectId carries the vehicle and fragment number."""
    oid = f"{vehicle:08x}{fragment:02x}" + "".join(rng.choice(list("0123456789abcdef"), 14))
    truck = track["length"] > 30.0
    return {
        "_id": {"$oid": oid},
        "timestamp": [float(v) for v in track["t"]],
        "x_position": [float(v) for v in track["x"]],
        "y_position": [float(v) for v in track["y"]],
        "road_segment_ids": [-1],
        "flags": ["fragment"],
        "length": track["length"],
        "width": 8.5 if truck else 6.2,
        "height": 12.0 if truck else 5.0,
        "merged_ids": [[{"$oid": oid}]],
        "fragment_ids": [{"$oid": oid}],
        "coarse_vehicle_class": 4 if truck else 0,
        "fine_vehicle_class": -1,
        "direction": track["direction"],
        "compute_node_id": "synthetic",
        "local_fragment_id": [[0]],
        "starting_x": float(track["x"][0]),
        "first_timestamp": float(track["t"][0]),
        "configuration_id": -1,
        "ending_x": float(track["x"][-1]),
        "last_timestamp": float(track["t"][-1]),
        "x_score": 0.0,
        "y_score": 0.0,
    }
