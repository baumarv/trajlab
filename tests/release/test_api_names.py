# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The renamed public functions (docs/contributing/code-style.md, guideline 1).

* No exported file uses an old name, except the alias lines that keep old imports working and the files that name
  the rename on purpose.
* Every alias is the same object as its new name and is not listed in ``__all__``.

The old names are assembled at run time so that this file does not contain them itself.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "export_public.py"
ALIAS_COMMENT = "# alias for code that predates the rename; not public"

#: old name -> new name
RENAMES = {
    "calculate" + "_surroundings": "compute_surroundings",
    "extract_all" + "_lane_changes": "detect_lane_changes",
    "extract" + "_ref_lines": "estimate_ref_lines",
    "extract_lanes" + "_rolling_tracker": "estimate_lanes_rolling_tracker",
    "infer" + "_lane_axis_sign": "estimate_lane_axis_sign",
    "reconstruction" + "_flags": "compute_reconstruction_flags",
}
#: modules that keep an old name as a private alias: module -> old names
ALIASES = {
    "trajlab": [
        "calculate" + "_surroundings",
        "extract_all" + "_lane_changes",
        "extract" + "_ref_lines",
        "extract_lanes" + "_rolling_tracker",
        "infer" + "_lane_axis_sign",
    ],
    "trajlab.processing": [
        "calculate" + "_surroundings",
        "extract_all" + "_lane_changes",
        "extract_lanes" + "_rolling_tracker",
        "infer" + "_lane_axis_sign",
    ],
    "trajlab.analysis.interactions.surroundings": ["calculate" + "_surroundings"],
    "trajlab.processing.lane_changes.detector": ["extract_all" + "_lane_changes"],
    "trajlab.processing.reference_line.reference_line": ["extract" + "_ref_lines"],
    "trajlab.processing.lanes.geometry": ["extract_lanes" + "_rolling_tracker"],
    "trajlab.processing.lanes.correction": ["infer" + "_lane_axis_sign"],
    "trajlab.processing.kinematics.filters": ["reconstruction" + "_flags"],
    "trajlab.processing.kinematics": ["reconstruction" + "_flags"],  # via the star import of filters
}
#: packages whose __all__ lists the new names
PACKAGES = {"trajlab", "trajlab.processing", "trajlab.processing.kinematics"}
#: exported files that name the old names on purpose, with the reason
NAMED_ON_PURPOSE = {
    "CHANGELOG.md": "lists the renames (old -> new)",
    "docs/contributing/code-style.md": "the 'before' example of guideline 1",
}

OLD = re.compile(r"\b(" + "|".join(RENAMES) + r")\b")


def _load_tool():
    spec = importlib.util.spec_from_file_location("export_public", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_public"] = mod
    spec.loader.exec_module(mod)
    return mod


def _exported_paths() -> list[str]:
    """Tracked and new (not ignored) files of the working tree that the export allowlist lets through."""
    ep = _load_tool()
    al = ep.Allowlist.parse((ROOT / "tools" / "export_allowlist.txt").read_text(encoding="utf-8"))
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [p for p in listed if al.allows(p) and not p.startswith(ep.PRIVATE_PREFIXES) and (ROOT / p).is_file()]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
@pytest.mark.skipif(not TOOL.is_file(), reason="export tool is private (not part of the public export)")
def test_no_exported_file_uses_an_old_name():
    hits = []
    for path in _exported_paths():
        if path in NAMED_ON_PURPOSE:
            continue
        try:
            text = (ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary files
        for no, line in enumerate(text.splitlines(), 1):
            if OLD.search(line) and not (ALIAS_COMMENT in line and re.match(r"^\w+ = \w+  #", line)):
                hits.append(f"{path}:{no}: {line.strip()}")
    assert hits == [], "old function names in exported files:\n" + "\n".join(hits)


@pytest.mark.parametrize("module", sorted(ALIASES))
def test_aliases_are_the_new_objects_and_not_public(module):
    mod = importlib.import_module(module)
    for old in ALIASES[module]:
        assert getattr(mod, old) is getattr(mod, RENAMES[old]), f"{module}.{old} is not {RENAMES[old]}"
        assert old not in getattr(mod, "__all__", []), f"{module}.__all__ lists the alias {old}"
        if module in PACKAGES:
            assert RENAMES[old] in mod.__all__, f"{module}.__all__ misses {RENAMES[old]}"
