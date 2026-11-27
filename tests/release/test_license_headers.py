# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Every Python file starts with the SPDX licence header, and the package metadata names the licence."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADER = ["# SPDX-FileCopyrightText: 2026 Marvin V. Baumann", "# SPDX-License-Identifier: MIT"]
#: folders with Python files (those that exist in this checkout)
FOLDERS = ("src", "applications", "tests", "examples", "docs", "tools")
SKIP = {"__pycache__", ".venv", "build", "site", "internal"}
#: Unpublished paths (``tools/private_paths.txt``, absent in the published repository) outside ``src/``: study and
#: evaluation scripts that are never exported. Unpublished library code under ``src/`` keeps the check, because it is
#: published with its paper.
_PRIVATE_LIST = ROOT / "tools" / "private_paths.txt"
UNPUBLISHED_SCRIPTS = tuple(
    line.strip()
    for line in (_PRIVATE_LIST.read_text(encoding="utf-8").splitlines() if _PRIVATE_LIST.exists() else [])
    if line.strip() and not line.startswith("#") and not line.startswith("src/")
)


def _python_files() -> list[Path]:
    files = []
    for folder in FOLDERS:
        for p in (ROOT / folder).rglob("*.py"):
            rel = p.relative_to(ROOT)
            if not SKIP.intersection(rel.parts) and not rel.as_posix().startswith(UNPUBLISHED_SCRIPTS):
                files.append(p)
    return sorted(files)


def test_every_python_file_has_the_spdx_header() -> None:
    files = _python_files()
    assert files
    missing = [str(p.relative_to(ROOT)) for p in files if p.read_text(encoding="utf-8").splitlines()[:2] != HEADER]
    assert not missing, f"{len(missing)} file(s) without the two-line SPDX header: {missing[:20]}"


def test_licence_file_and_package_metadata() -> None:
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
