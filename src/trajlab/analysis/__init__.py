# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Analyses on pipeline output: data quality, surrounding vehicles, statistics and traffic quantities.

* ``analysis.quality``: reconstruction and lane-assignment quality measures.
* ``analysis.interactions``: surrounding vehicles and neighbours of every trajectory point.
* ``analysis.statistics``: bootstrap confidence intervals, agreement measures and paired tests.
* ``analysis.traffic``: macroscopic quantities (Edie).
"""

from __future__ import annotations

import importlib

__all__: list[str] = []

# Parts that are not in every distribution of the package, loaded by name: the published package has no such
# module, and a static import would fail its type check.
try:
    _merge_table = importlib.import_module("trajlab.analysis.events.merge_table")
    _event_schema = importlib.import_module("trajlab.analysis.events.schema")
except ImportError:  # pragma: no cover - the published package
    pass
else:
    build_merge_table = _merge_table.build_merge_table  # old name and return form; not public
    detect_merges = _merge_table.detect_merges
    detect_merges_with_timeseries = _merge_table.detect_merges_with_timeseries
    MERGE_COLUMNS = _event_schema.MERGE_COLUMNS
    to_ots_vocabulary = _event_schema.to_ots_vocabulary
    __all__ += ["MERGE_COLUMNS", "detect_merges", "detect_merges_with_timeseries", "to_ots_vocabulary"]
