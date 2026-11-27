# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Environment variables of the library, the applications and the tools (``TRAJLAB_*``).

All variables are named ``TRAJLAB_<NAME>`` (e.g. ``TRAJLAB_DATA_ROOT``, ``TRAJLAB_EXID_DIR``). Read every variable
through :func:`get` (or :func:`require`), never through ``os.environ`` directly, so that the name is checked in one
place.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

__all__ = ["PREFIX", "name", "get", "require"]

#: Prefix of the environment variables.
PREFIX = "TRAJLAB_"


def name(var: str) -> str:
    """Return the full name of a variable.

    Args:
        var: ``TRAJLAB_<NAME>`` or ``<NAME>``.

    Returns:
        ``TRAJLAB_<NAME>``.
    """
    return var if var.startswith(PREFIX) else PREFIX + var


def get(var: str, default: str | None = None, environ: Mapping[str, str] | None = None) -> str | None:
    """Return the value of an environment variable.

    Args:
        var: ``TRAJLAB_<NAME>`` (``<NAME>`` is accepted as well).
        default: Returned when the variable is not set.
        environ: Mapping to read from; default ``os.environ``.

    Returns:
        The value of ``TRAJLAB_<NAME>`` if set, else ``default``.
    """
    env = os.environ if environ is None else environ
    return env.get(name(var), default)


def require(var: str, environ: Mapping[str, str] | None = None) -> str:
    """Return the value of an environment variable that must be set (see :func:`get`).

    Args:
        var: ``TRAJLAB_<NAME>`` (``<NAME>`` is accepted as well).
        environ: Mapping to read from; default ``os.environ``.

    Returns:
        The value.

    Raises:
        KeyError: If ``TRAJLAB_<NAME>`` is not set.
    """
    value = get(var, environ=environ)
    if value is None:
        raise KeyError(name(var))
    return value
