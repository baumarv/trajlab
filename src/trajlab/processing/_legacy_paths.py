# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Module paths of ``trajlab.processing`` from before its subpackages were named after the steps.

An import of an old path returns the module at its new path (the same object), so that code which predates the
move keeps working. ``trajlab.processing._steps`` has no single new module; it is a package that holds ``EPS``. The
step modules (``_steps.*``, later ``<step>/_step.py``) are now the private wrappers of ``processing.pipeline``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import types

_OLD = "trajlab.processing."

#: Old module path (below ``trajlab.processing``) -> new module path (below ``trajlab.processing``).
MOVED = {
    "alignment.reference_line": "reference_line.reference_line",
    "alignment.road_reference": "reference_line.road_reference",
    "alignment.projection": "reference_line.projection",
    "alignment.perspective": "perspective.correction",
    "alignment.perspective_model": "perspective.model",
    "alignment.views": "perspective.views",
    "alignment.joint_offset": "perspective.joint_offset",
    "alignment.spatial_correction": "kinematics.spatial_correction",
    "reconstruction": "kinematics",
    "reconstruction.montanino_punzo": "kinematics.montanino_punzo",
    "reconstruction.savgol": "kinematics.savgol",
    "reconstruction.filters": "kinematics.filters",
    "reconstruction.platoon": "kinematics.platoon",
    "reconstruction.resampling": "surroundings.resampling",
    "lane_changes.detector": "lane_changes",
    "_steps.projection": "pipeline",
    "reference_line._step": "pipeline",
    "_steps.perspective": "pipeline",
    "perspective._step": "pipeline",
    "_steps.alignment": "pipeline",
    "alignment._step": "pipeline",
    "_steps.stitching_imputation": "pipeline",
    "stitching._step": "pipeline",
    "_steps.kinematics": "pipeline",
    "kinematics._step": "pipeline",
    "_steps.lane_geometry": "pipeline",
    "lanes._geometry_step": "pipeline",
    "_steps.lane_assignment": "pipeline",
    "lanes._assignment_step": "pipeline",
    "_steps.lane_change_detection": "pipeline",
    "lane_changes._step": "pipeline",
    "_steps.output_grid_surroundings": "pipeline",
    "surroundings._step": "pipeline",
}
#: The old package ``_steps``: built here, with the names of its ``__init__``.
STEPS_PACKAGE = "_steps"


class _Loader(importlib.abc.Loader):
    """Put the module of the new path into ``sys.modules`` under the old path."""

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        """Use the default module; ``exec_module`` replaces it.

        Args:
            spec: Spec of the old path.
        """
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        """Bind the old path to the new module (or fill the ``_steps`` package).

        Args:
            module: The module created for the old path.
        """
        old = module.__name__.removeprefix(_OLD)
        if old == STEPS_PACKAGE:
            from trajlab.processing._common import EPS

            module.EPS = EPS  # type: ignore[attr-defined]
            module.__all__ = ["EPS"]  # type: ignore[attr-defined]
            return
        sys.modules[module.__name__] = importlib.import_module(_OLD + MOVED[old])


class _Finder(importlib.abc.MetaPathFinder):
    """Find the old module paths of ``trajlab.processing``."""

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        """Return a spec for an old path, None for every other module.

        Args:
            fullname: Dotted module name.
            path: Search path of the parent package (unused).
            target: Module being reloaded (unused).

        Returns:
            The spec of the old path, or None.
        """
        if not fullname.startswith(_OLD):
            return None
        old = fullname.removeprefix(_OLD)
        if old != STEPS_PACKAGE and old not in MOVED:
            return None
        is_package = old == STEPS_PACKAGE or MOVED[old] == "kinematics"
        return importlib.machinery.ModuleSpec(fullname, _LOADER, is_package=is_package)


_LOADER = _Loader()
_FINDER = _Finder()


def install() -> None:
    """Put the finder first in ``sys.meta_path`` (once), ahead of the finder of the file system."""
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
