# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Every parameter of the public API that holds a physical quantity documents its unit in brackets.

The test reads the package source with ``ast`` (nothing is imported), walks the public functions and the methods of
public classes, and checks the Google-style ``Args:`` section of each docstring: a parameter whose name looks like a
physical quantity (see ``QUANTITY_SUFFIXES`` and ``QUANTITY_WORDS``) needs an entry that contains a unit in square
brackets, e.g. ``[m]``, ``[m/s]``, ``[s]``, ``[Hz]`` or ``[-]`` for a dimensionless value. The constructor
parameters of a class are documented in the class docstring (Google style), so ``__init__`` is checked against it.

Names that match the patterns but are no quantities are listed in ``NOT_A_QUANTITY`` (any function) or
``NOT_A_QUANTITY_IN`` (one function), each with the reason.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "trajlab"

#: Name endings that carry a unit.
QUANTITY_SUFFIXES = ("_m", "_s", "_sec", "_hz", "_mps", "_mps2", "_kmh", "_deg", "_rad")

#: Names (or last ``_`` components of names, e.g. ``min_gap``) that denote a physical quantity.
QUANTITY_WORDS = frozenset(
    {
        "v", "v0", "a", "b", "s0", "T", "tau", "dt", "gap", "speed", "accel", "jerk", "spacing", "headway",
        "length", "width", "dist", "distance", "offset", "duration", "window", "horizon", "radius", "threshold",
        "tol", "cutoff",
    }
)  # fmt: skip

#: Name endings that never denote a quantity: column names and column lists.
NOT_A_QUANTITY_SUFFIXES = ("_col", "_cols", "_column", "_columns")

#: Parameter names that are no quantity wherever they occur, with the reason.
NOT_A_QUANTITY: dict[str, str] = {
    "self": "the instance",
    "cls": "the class",
}

#: Parameter names that are no quantity in one function: ``(module path relative to src/trajlab, qualified
#: function name, parameter) -> reason``.
NOT_A_QUANTITY_IN: dict[tuple[str, str, str], str] = {
    ("analysis/quality/lane_metrics.py", "method_agreement", "a"): "first lane labelling (a frame)",
    ("analysis/quality/lane_metrics.py", "method_agreement", "b"): "second lane labelling (a frame)",
    ("analysis/quality/lane_metrics.py", "method_agreement", "col_a"): "label column name of a",
    ("analysis/quality/lane_metrics.py", "method_agreement", "col_b"): "label column name of b",
    ("analysis/statistics/tests.py", "mcnemar_exact", "a"): "boolean verdicts of the first method",
    ("analysis/statistics/tests.py", "mcnemar_exact", "b"): "boolean verdicts of the second method",
    ("datasets/i24/runner.py", "run_i24motion", "window"): "the fragments of one window (a frame)",
    ("io/synthetic.py", "make_scenario", "include_length"): "flag: add the length column",
    ("io/synthetic.py", "default_scenario", "include_length"): "flag: add the length column",
}

try:  # entries of the code that is not published
    from tests.private.release_lists import NOT_A_QUANTITY_IN as _PRIVATE_NOT_A_QUANTITY_IN
except ImportError:  # the published repository
    _PRIVATE_NOT_A_QUANTITY_IN = {}
NOT_A_QUANTITY_IN.update(_PRIVATE_NOT_A_QUANTITY_IN)

_UNIT = re.compile(r"\[[^\[\]]+\]")
_ENTRY = re.compile(r"^(\*{0,2}[A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*:(.*)$")


def is_quantity(name: str) -> bool:
    """Return whether a parameter name looks like a physical quantity.

    Args:
        name: Parameter name without stars.

    Returns:
        True if the name ends with a unit suffix or is (or ends with ``_`` and) one of the quantity words.
    """
    if name.endswith(NOT_A_QUANTITY_SUFFIXES):
        return False
    if name.endswith(QUANTITY_SUFFIXES):
        return True
    return name in QUANTITY_WORDS or name.rsplit("_", 1)[-1] in QUANTITY_WORDS


def args_section(doc: str) -> dict[str, str]:
    """Parse the ``Args:`` section of a Google-style docstring.

    Args:
        doc: Cleaned docstring (``ast.get_docstring``).

    Returns:
        Parameter name (without stars) -> its entry text, continuation lines joined; empty without ``Args:``.
    """
    lines = doc.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() in ("Args:", "Arguments:", "Parameters:"))
    except StopIteration:
        return {}
    head_indent = len(lines[start]) - len(lines[start].lstrip())
    out: dict[str, str] = {}
    entry_indent: int | None = None
    name: str | None = None
    for line in lines[start + 1 :]:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= head_indent:
            break  # next section
        if entry_indent is None:
            entry_indent = indent
        match = _ENTRY.match(line.strip()) if indent == entry_indent else None
        if match:
            name = match.group(1).lstrip("*")
            out[name] = match.group(2).strip()
        elif name is not None:
            out[name] += " " + line.strip()
    return out


def _params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Return the parameter names of a function (positional, keyword-only and starred)."""
    a = fn.args
    names = [p.arg for p in [*a.posonlyargs, *a.args, *a.kwonlyargs]]
    names += [p.arg for p in (a.vararg, a.kwarg) if p is not None]
    return names


def _is_overload(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether a function is a ``typing.overload`` stub (documented on the implementation)."""
    return any(
        (isinstance(d, ast.Name) and d.id == "overload") or (isinstance(d, ast.Attribute) and d.attr == "overload")
        for d in fn.decorator_list
    )


def _public_functions(tree: ast.Module):
    """Yield ``(qualified name, function node, docstring)`` for the public functions and methods of a module.

    Module-level functions and the methods of module-level classes are visited (not nested functions); names with a
    leading underscore are skipped, except ``__init__``, which is checked against the class docstring.

    Args:
        tree: Parsed module.

    Yields:
        The qualified name, the function node and the docstring to check ("" if there is none).
    """
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_") and not _is_overload(node):
                yield node.name, node, ast.get_docstring(node) or ""
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            class_doc = ast.get_docstring(node) or ""
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or _is_overload(item):
                    continue
                if item.name == "__init__":
                    yield f"{node.name}.__init__", item, class_doc
                elif not item.name.startswith("_"):
                    yield f"{node.name}.{item.name}", item, ast.get_docstring(item) or ""


def unit_gaps(package: Path = PACKAGE) -> list[str]:
    """Return the quantity parameters of the public API without a unit in their ``Args`` entry.

    Args:
        package: Root folder of the package.

    Returns:
        One line per gap: ``"<module>: <function>(<parameter>): <problem>"``, sorted by module.
    """
    gaps = []
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(package).as_posix()
        if any(part.startswith("_") and part != "__init__.py" for part in path.relative_to(package).parts):
            continue  # private modules
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for qualname, fn, doc in _public_functions(tree):
            documented = args_section(doc)
            for name in _params(fn):
                if name in NOT_A_QUANTITY or (rel, qualname, name) in NOT_A_QUANTITY_IN or not is_quantity(name):
                    continue
                if name not in documented:
                    gaps.append(f"{rel}: {qualname}({name}): no Args entry")
                elif not _UNIT.search(documented[name]):
                    gaps.append(f"{rel}: {qualname}({name}): no [unit]")
    return gaps


def test_exception_list_names_existing_parameters():
    """Every per-function exception names a parameter that exists (no stale entries)."""
    stale = []
    for rel, qualname, name in NOT_A_QUANTITY_IN:
        tree = ast.parse((PACKAGE / rel).read_text(encoding="utf-8"))
        found = {q: _params(fn) for q, fn, _ in _public_functions(tree)}
        if name not in found.get(qualname, []):
            stale.append(f"{rel}: {qualname}({name})")
    assert not stale, "stale entries in NOT_A_QUANTITY_IN:\n" + "\n".join(stale)


def test_quantity_parameters_document_their_unit():
    """Every quantity parameter of the public API has an ``Args`` entry with a ``[unit]``."""
    gaps = unit_gaps()
    assert not gaps, f"{len(gaps)} quantity parameter(s) without a [unit] in their Args entry:\n" + "\n".join(gaps)
