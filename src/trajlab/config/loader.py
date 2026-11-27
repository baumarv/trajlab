# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Presets and site files shipped with the package (``config/presets/*.yaml``, ``config/sites/*.yaml``).

Presets:

* ``default``: the library defaults.
* ``drone_hgv_paper``: the exact processing chain of the ANT 2027 paper (drone data with heavy goods
  vehicles; perspective correction per camera view).
* ``drone_topdown``: near-nadir drone data (highD, exiD): no perspective correction.
* ``roadside_camera``: oblique roadside cameras (NGSIM): no perspective correction, auxiliary-lane zones
  required.
* ``ngsim``: ``roadside_camera`` adapted to NGSIM I-80 and US-101 (no road-edge alignment, no conflict resolution,
  detector threshold above the lateral-speed noise); with the site files ``ngsim_i80`` and ``ngsim_us101``.
* ``i24_motion``: I-24 MOTION (oblique pole cameras, provider fragments): no perspective correction, stitching
  off (``stitching.enabled = True`` runs the overlap cascade), 25 Hz; lanes and zones from the corridor site files.

Site settings (number of main lanes, auxiliary-lane zones) are added per site, e.g. with
:func:`site_config_from_attrs` for readers that provide them, or from a site file.

Site files (YAML) have ``name``, ``dataset``, ``description``, ``lane_source`` (``pipeline``, ``provider``, ``map``,
``lane_drop``), optionally ``pipeline`` (a partial configuration merged into a preset, e.g. lanes, zones, the
stitching cascade of a site) and dataset-specific keys (lane chains of a map, provider lane roles, ...). Load one with
``load_site(name)``; ``site_pipeline_config(name)`` returns its partial configuration for ``load_preset(..., site=)``.

Dataset files (``config/datasets/*.yaml``) describe a dataset: reader, environment variable(s), conventions and
speed limit (``load_dataset``, ``speed_limit_mps``).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from importlib import resources
from typing import Any

import pandas as pd
import yaml

from trajlab.config.pipeline import PipelineConfig

__all__ = ["list_presets", "list_sites", "load_preset", "load_site", "preset_dict", "site_config_from_attrs",
           "site_pipeline_config", "list_datasets", "load_dataset", "speed_limit_mps"]  # fmt: skip

#: Conversion of a speed limit to m/s, written as the paper code wrote it (130 / 3.6, 65 * 0.44704), so that
#: the values are bit-identical.
_TO_MPS: dict[str, Callable[[float], float]] = {
    "km/h": lambda v: v / 3.6,
    "mph": lambda v: v * 0.44704,
    "m/s": lambda v: v,
}

_DATA = resources.files(__package__)


def _names(folder: str) -> list[str]:
    """Return the sorted names (without ``.yaml``) of the YAML files in a package data folder."""
    return sorted(p.name[:-5] for p in _DATA.joinpath(folder).iterdir() if p.name.endswith(".yaml"))


def list_presets() -> list[str]:
    """Return the names of the shipped presets.

    Returns:
        Sorted preset names, usable with :func:`load_preset`.
    """
    return _names("presets")


def preset_dict(name: str) -> dict[str, Any]:
    """Return a preset as a partial configuration dict (comments removed).

    Args:
        name: Preset name (see :func:`list_presets`).

    Returns:
        Partial configuration for ``PipelineConfig.from_dict``: the top-level keys of the preset file without those
        starting with ``_``.

    Raises:
        KeyError: If there is no preset ``name``.
    """
    if name not in list_presets():
        raise KeyError(f"unknown preset {name!r}; available: {list_presets()}")
    data = yaml.safe_load(_DATA.joinpath("presets", f"{name}.yaml").read_text(encoding="utf-8")) or {}
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``base`` with ``extra`` merged in recursively (``extra`` wins; dicts are merged)."""
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_preset(name: str, site: Mapping[str, Any] | None = None, **overrides: Any) -> PipelineConfig:
    """Build a configuration from a preset, optionally with site settings and overrides.

    Args:
        name: Preset name (see :func:`list_presets`).
        site: Partial configuration with the site settings, e.g. ``{"lanes": {"n_main_lanes": 3,
            "auxiliary_lane_zones": [...]}}``; its dict-valued keys not starting with ``_`` are merged into the
            preset (other keys, e.g. ``name``, are ignored).
        **overrides: Further sections as dicts, merged last (e.g. ``resampling={"rate_hz": 10.0}``).

    Returns:
        The configuration.

    Raises:
        KeyError: If there is no preset ``name``; raised by :func:`preset_dict`.
        TypeError: If a section of the preset, ``site`` or ``overrides`` has an unknown option; raised by the
            section constructors called in ``PipelineConfig.from_dict`` (unknown sections only warn).
        ValueError: If an option has a value outside its allowed choices; raised by the ``__post_init__`` checks of
            the sections.

    Examples:
        >>> import trajlab
        >>> config = trajlab.load_preset("drone_hgv_paper", site={"lanes": {"n_main_lanes": 3}})
        >>> config.lanes.assignment_method
        'hmm'
    """  # noqa: DOC502
    data = preset_dict(name)
    if site:
        data = _merge(data, {k: v for k, v in site.items() if not k.startswith("_") and isinstance(v, dict)})
    if overrides:
        data = _merge(data, overrides)
    return PipelineConfig.from_dict(data)


def site_config_from_attrs(gdf: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Return the site settings provided by a reader in ``gdf.attrs``.

    Readers of datasets with a known lane layout store ``n_lanes`` and, where present,
    ``auxiliary_lane_zones`` in ``attrs``.

    Args:
        gdf: Output of a reader.

    Returns:
        ``{"lanes": {"n_main_lanes": int, "auxiliary_lane_zones": [zone dicts]}}`` with the settings found (empty
        dict if the reader provides none).
    """
    lanes: dict[str, Any] = {}
    if "n_lanes" in gdf.attrs:
        lanes["n_main_lanes"] = int(gdf.attrs["n_lanes"])
    if gdf.attrs.get("auxiliary_lane_zones"):
        lanes["auxiliary_lane_zones"] = list(gdf.attrs["auxiliary_lane_zones"])
    return {"lanes": lanes} if lanes else {}


def list_sites() -> list[str]:
    """Return the names of the shipped site files.

    Returns:
        Sorted site names (``config/sites/*.yaml`` without the extension), usable with :func:`load_site`.
    """
    return _names("sites")


def load_site(name: str) -> dict[str, Any]:  # Any: free-form YAML content
    """Return the content of the site file ``config/sites/<name>.yaml``.

    Args:
        name: Site name (see :func:`list_sites`).

    Returns:
        The parsed YAML (``name``, ``dataset``, ``description``, ``lane_source``, optionally ``pipeline`` and
        dataset-specific keys).

    Raises:
        KeyError: If there is no site ``name``.
    """
    if name not in list_sites():
        raise KeyError(f"unknown site {name!r}; available: {list_sites()}")
    return yaml.safe_load(_DATA.joinpath("sites", f"{name}.yaml").read_text(encoding="utf-8"))


def site_pipeline_config(name: str) -> dict[str, Any]:
    """Return the partial pipeline configuration of a site.

    Args:
        name: Site name (see :func:`list_sites`).

    Returns:
        A deep copy of the ``pipeline`` key of the site file (empty dict if it has none), for
        ``load_preset(..., site=)``.
    """
    return copy.deepcopy(load_site(name).get("pipeline", {}))


def list_datasets() -> list[str]:
    """Return the names of the shipped dataset files.

    Returns:
        Sorted dataset names (``config/datasets/*.yaml`` without the extension), usable with :func:`load_dataset`.
    """
    return _names("datasets")


def load_dataset(name: str) -> dict[str, Any]:  # Any: free-form YAML content
    """Return the content of the dataset file ``config/datasets/<name>.yaml``.

    Args:
        name: Dataset name (see :func:`list_datasets`).

    Returns:
        The parsed YAML: reader, environment variable(s), conventions, speed limit.

    Raises:
        KeyError: If there is no dataset file ``name``.
    """
    if name not in list_datasets():
        raise KeyError(f"unknown dataset {name!r}; available: {list_datasets()}")
    return yaml.safe_load(_DATA.joinpath("datasets", f"{name}.yaml").read_text(encoding="utf-8"))


def speed_limit_mps(name: str) -> float | None:
    """Return the speed limit of a dataset [m/s], converted from its native unit.

    Args:
        name: Dataset name (see :func:`list_datasets`).

    Returns:
        The speed limit [m/s], or None if the dataset file has none. The conversion is written as in the paper code
        (``130 / 3.6``, ``65 * 0.44704``) so that the values are bit-identical.
    """
    limit = load_dataset(name).get("speed_limit")
    if limit is None:
        return None
    return _TO_MPS[limit["unit"]](limit["value"])
