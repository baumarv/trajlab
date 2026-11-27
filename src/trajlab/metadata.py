# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Access to the run metadata that :func:`trajlab.run_pipeline` attaches to its output.

The pipeline stores its run metadata (configuration, library version and git commit, dependency versions, rows and
vehicles per step, perspective and lane-geometry results; see
:func:`trajlab.processing.pipeline.build_run_metadata`) in ``out.attrs["trajlab"]``. Read it with
:func:`run_metadata` instead of indexing ``attrs`` directly.

Example:
    >>> import pandas as pd
    >>> from trajlab.metadata import run_metadata
    >>> out = pd.DataFrame()
    >>> out.attrs["trajlab"] = {"config": {}}
    >>> run_metadata(out)
    {'config': {}}
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["RUN_METADATA_KEY", "has_run_metadata", "run_metadata"]

#: Key under which the outputs store the run metadata in ``attrs``.
RUN_METADATA_KEY = "trajlab"


def _attrs(obj: Any) -> Mapping[str, Any]:  # Any: a DataFrame-like object with ``attrs`` or the mapping itself
    """Return the ``attrs`` mapping of ``obj``, or ``obj`` itself if it is a mapping; raise ``TypeError`` otherwise."""
    attrs = getattr(obj, "attrs", obj)
    if not isinstance(attrs, Mapping):
        raise TypeError(f"expected an object with an 'attrs' mapping or a mapping, got {type(obj).__name__}")
    return attrs


def has_run_metadata(obj: Any) -> bool:  # Any: see run_metadata
    """Return whether ``obj`` carries run metadata.

    Args:
        obj: A pipeline output (anything with an ``attrs`` mapping) or the ``attrs`` mapping itself.

    Returns:
        True if ``attrs["trajlab"]`` is present.

    Raises:
        TypeError: If ``obj`` has no ``attrs`` mapping and is not a mapping; raised by the helper ``_attrs``.
    """  # noqa: DOC502
    return RUN_METADATA_KEY in _attrs(obj)


def run_metadata(obj: Any, default: dict[str, Any] | None = None) -> dict[str, Any]:  # Any: JSON-compatible values
    """Return the run metadata of a pipeline output.

    Args:
        obj: A pipeline output (anything with an ``attrs`` mapping) or the ``attrs`` mapping itself.
        default: Returned when the key is absent; None raises ``KeyError`` instead.

    Returns:
        The run-metadata dict (the object stored in ``attrs``, not a copy).

    Raises:
        KeyError: If ``attrs["trajlab"]`` is absent and no ``default`` is given.
        TypeError: If ``obj`` has no ``attrs`` mapping and is not a mapping; raised by the helper ``_attrs``.
    """  # noqa: DOC503
    attrs = _attrs(obj)
    if RUN_METADATA_KEY in attrs:
        meta: dict[str, Any] = attrs[RUN_METADATA_KEY]
        return meta
    if default is not None:
        return default
    raise KeyError(f"no run metadata: attrs[{RUN_METADATA_KEY!r}] is absent")
