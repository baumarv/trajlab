# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Readers for public trajectory datasets: one adapter per dataset onto the internal format.

Every reader returns a GeoDataFrame with the raw positions of one recording (never the dataset's own speeds or
accelerations, so the pipeline processes the data like any other recording) and these columns:

* ``id`` (int), ``datum`` (datetime64), ``class`` (canonical: ``Car``, ``Van``, ``Truck``, ``Bus``,
  ``Motorcycle``, ``Other``; ``Truck``/``Bus`` count as heavy vehicles in the pipeline), ``class_provider`` (the
  dataset's label), ``length`` and ``width`` (m, where available);
* **road-aligned datasets** (highD, RWTH A43, NGSIM, UTE, I-24 MOTION): ``pos_lon`` (m, along the direction of
  travel, starting at 0) and ``pos_lat`` (m, positive to the left of the direction of travel, ≥ 0), ``geometry`` =
  Point(pos_lon, pos_lat) without CRS, ``attrs["coordinates"] = "road"``. Pass the frame of one driving direction to
  ``run_pipeline(gdf, None, config)``; the projection step is skipped.
* **planar datasets** (exiD, INTERACTION, MONA, DLR HT, Automatum): UTM or local x/y in metres as
  ``geometry``, ``orientation`` (+1 / −1: sign of the track displacement along the principal axis of all positions),
  ``attrs["coordinates"] = "planar"``. Use ``reference_line(gdf, direction)`` (or a user-supplied line, e.g. from
  OSM for curved sites) and pass the frame of that direction with the line to the pipeline.
* lane ground truth where the dataset has lane IDs: ``lane_gt`` in the pipeline's convention (1 = rightmost main
  lane, increasing to the left, 0 = auxiliary lane, −1 = not evaluated) and ``lane_provider`` (the raw ID).

``read_dataset(name, ...)`` dispatches by name (``DATASETS``). The readers only read; no file is written (except
the optional parquet cache of ``read_automatum`` when a ``cache_dir`` is given) and nothing is
extracted from zip archives (highD and DLR HT are read from the zip directly). Licences: the datasets may not be
redistributed; keep derived data local.

Documented limitations: NGSIM provider lanes contain known errors (Coifman & Li 2017); INTERACTION/MONA lanes exist
only in their maps (no ``lane_gt``); UTE has no classes (heavy vehicles from the length) and its lane order is an
assumption (see the dataset documentation).
"""

# The registry re-exports the reader modules (star imports) and a few helpers used by tests and applications.
# ruff: noqa: F401, F405

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import geopandas as gpd
import pandas as pd

from trajlab.io.readers.a43 import read_a43
from trajlab.io.readers.automatum import automatum_lane_types, read_automatum
from trajlab.io.readers.base import (
    CANONICAL,
    FT,
    _CLASS_MAP,
    _orientation,
    _planar_frame,
    _road_frame,
    canonical_class,
    reference_line,
)
from trajlab.io.readers.dlrht import *  # noqa: F403
from trajlab.io.readers.exid import *  # noqa: F403
from trajlab.io.readers.highd import read_highd
from trajlab.io.readers.i24_motion import *  # noqa: F403
from trajlab.io.readers.interaction import *  # noqa: F403
from trajlab.io.readers.mona import *  # noqa: F403
from trajlab.io.readers.ngsim import *  # noqa: F403
from trajlab.io.readers.ute import *  # noqa: F403
from trajlab.io.readers.ute import _ute_columns, _ute_lane_offsets, _ute_lane_profile  # noqa: F401 - used by tests

# Optional readers that are not in every distribution of the package (DATASETS, ALIASES, EXPORTS), loaded by
# name: the published package has no such module, and a static import would fail its type check.
_extra: ModuleType | None
try:
    _extra = importlib.import_module("trajlab.io.readers.extra")
except ImportError:  # pragma: no cover - the published package
    _extra = None
else:
    globals().update(_extra.EXPORTS)


def _read_exid(recording_id: int, base_dir: Path | str | None = None, **kwargs: Any) -> gpd.GeoDataFrame:
    """Read an exiD recording with canonical classes (``read_exid``; the exiD label moves to ``class_provider``).

    Args:
        recording_id: exiD recording number.
        base_dir: exiD root; None: ``TRAJLAB_EXID_DIR``.
        **kwargs: Further keyword arguments of ``read_exid`` (``base_timestamp``).

    Returns:
        The ``read_exid`` frame with ``attrs`` ``coordinates = "planar"`` and ``source = "exiD"``.
    """
    from trajlab.io.readers.exid import read_exid

    gdf = read_exid(recording_id, base_dir, **kwargs)
    gdf["class_provider"] = gdf[C.CLASS]
    gdf[C.CLASS] = [canonical_class(c) for c in gdf[C.CLASS]]
    gdf.attrs.update({"coordinates": "planar", "source": "exiD"})
    return gdf


#: Dataset key -> reader (``read_dataset`` also accepts the aliases listed there).
DATASETS: dict[str, Callable[..., pd.DataFrame]] = {
    "highd": read_highd,
    "exid": _read_exid,
    "a43": read_a43,
    "ngsim": read_ngsim,
    "ngsim_reconstructed": read_ngsim_reconstructed,
    "ngsim_relabelled": read_ngsim_relabelled,
    "interaction": read_interaction,
    "mona": read_mona,
    "dlrht": read_dlrht,
    "automatum": read_automatum,
    "ute": read_ute,
    "i24motion": read_i24motion,
}
if _extra is not None:
    DATASETS.update(_extra.DATASETS)


#: Names and aliases accepted by ``read_dataset`` (matched without case, spaces and hyphens).
_ALIASES: dict[str, str] = {
    "highd": "highd",
    "exid": "exid",
    "rwtha43": "a43",
    "a43": "a43",
    "ngsim": "ngsim",
    "interaction": "interaction",
    "mona": "mona",
    "ngsimreconstructed": "ngsim_reconstructed",
    "ngsimrelabelled": "ngsim_relabelled",
    "coifmanli": "ngsim_relabelled",
    "dlrht": "dlrht",
    "dlr": "dlrht",
    "automatum": "automatum",
    "ute": "ute",
    "ubiquitoustrafficeyes": "ute",
    "i24motion": "i24motion",
    "i24": "i24motion",
}
if _extra is not None:
    _ALIASES.update(_extra.ALIASES)


def read_dataset(name: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
    """Read one recording of a dataset, dispatching by name.

    The name is matched case-insensitively without spaces and hyphens; aliases: ``rwtha43`` -> ``a43``,
    ``ngsimreconstructed`` -> ``ngsim_reconstructed``, ``ngsimrelabelled`` / ``coifmanli`` -> ``ngsim_relabelled``,
    ``dlr`` -> ``dlrht``, ``ubiquitoustrafficeyes`` -> ``ute``, ``i24`` -> ``i24motion``.

    Args:
        name: Dataset name, a key of ``DATASETS`` or an alias.
        *args: Positional arguments of the reader.
        **kwargs: Keyword arguments of the reader.

    Returns:
        The reader's output: a GeoDataFrame, except for ``ngsim_reconstructed`` (a plain DataFrame).

    Raises:
        KeyError: If the name is not a known dataset.
    """
    key = name.strip().lower().replace("-", "").replace(" ", "")
    key = _ALIASES.get(key, key)
    if key not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}")
    return DATASETS[key](*args, **kwargs)
