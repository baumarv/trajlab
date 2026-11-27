# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The processing steps do not import the configuration; the pipeline translates it (``processing/_config_adapter``).

Every module of the step packages ``trajlab.processing.<step>`` is scanned for imports of ``trajlab.config``,
including those under ``TYPE_CHECKING``. The neutral modules that the steps share with the configuration
(``trajlab.road_layout``, ``trajlab.reconstruction_params``) import neither the configuration nor the steps.
"""

import ast
from pathlib import Path

import pytest

PROCESSING = Path(__file__).resolve().parents[2] / "src" / "trajlab" / "processing"
STEP_PACKAGES = sorted(p.name for p in PROCESSING.iterdir() if (p / "__init__.py").is_file())
NEUTRAL = [PROCESSING.parent / "road_layout.py", PROCESSING.parent / "reconstruction_params.py"]


def _imported_modules(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def test_the_step_packages_are_found():
    assert {"reference_line", "perspective", "alignment", "stitching", "kinematics", "lanes", "lane_changes",
            "events", "surroundings"} <= set(STEP_PACKAGES)  # fmt: skip


@pytest.mark.parametrize("package", STEP_PACKAGES)
def test_step_package_does_not_import_the_configuration(package):
    hits = [
        f"{path.relative_to(PROCESSING)}: {name}"
        for path in sorted((PROCESSING / package).rglob("*.py"))
        for name in _imported_modules(path)
        if name == "trajlab.config" or name.startswith("trajlab.config.")  # also "from trajlab import config"
    ]
    assert hits == [], "step packages import trajlab.config:\n" + "\n".join(sorted(set(hits)))


def test_no_step_file_remains():
    assert sorted(p.relative_to(PROCESSING).as_posix() for p in PROCESSING.rglob("_*step*.py")) == []


@pytest.mark.parametrize("path", NEUTRAL, ids=[p.name for p in NEUTRAL])
def test_neutral_modules_import_neither_configuration_nor_steps(path):
    bad = [n for n in _imported_modules(path) if n.startswith(("trajlab.config", "trajlab.processing"))]
    assert bad == []
