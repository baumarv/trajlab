# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Configuration schema: every option with its type, default, allowed values, status and description.

The schema is derived from the configuration dataclasses in :mod:`trajlab.config` (field,
type and default) and the ``Attributes`` sections of their docstrings (description), so it cannot drift from
the code. :func:`validate_config` checks a (partial) configuration dict against it before
``PipelineConfig.from_dict`` builds the objects; ``docs/configuration.md`` is generated from it
(``python docs/scripts/make_config_docs.py``).

Main functions: :func:`config_schema` and :func:`validate_config`.
"""

from __future__ import annotations

import dataclasses
import inspect
import re
import types
import typing
from collections.abc import Mapping
from typing import Any

from trajlab.config import pipeline as cfg

CHOICES: dict[tuple[str, str], tuple[str, ...]] = {
    ("perspective", "correction"): cfg.PERSPECTIVE_CORRECTIONS,
    ("perspective", "view_detection"): cfg.VIEW_DETECTIONS,
    ("perspective", "joint_offset_scope"): cfg.JOINT_OFFSET_SCOPES,
    ("kinematics", "method"): cfg.KINEMATICS_METHODS,
    ("lanes", "gmm_model"): cfg.GMM_MODELS,
    ("lanes", "assignment_method"): cfg.LANE_ASSIGNMENT_METHODS,
}
"""Allowed values of the options that take one of a fixed set of strings."""

EXPERIMENTAL: dict[tuple[str, str], str] = {
    ("perspective", "joint_offset_scope"): "only used by the experimental 'joint_gmm' correction",
    ("kinematics.mp", "platoon_consistency"): "Montanino & Punzo platoon post-pass, not extended",
}
"""Options that belong to documented, not adopted experiments."""

EXPERIMENTAL_VALUES: dict[tuple[str, str], dict[str, str]] = {
    ("perspective", "correction"): {
        "lateral_class_offset": "geometric model of the offset, not used for the papers",
        "joint_gmm": "joint estimation of offset and lanes, not adopted",
    },
    ("perspective", "view_detection"): {"seams": "camera views from the seam detector, experimental"},
}
"""Experimental values of otherwise supported options."""

OBSOLETE: dict[tuple[str, str], str] = {
    ("alignment", "edge_freeze_bins"): "legacy setting in bins; use alignment.edge_freeze_m",
    ("lane_change", "sewma_alpha"): "deprecated (read at 30 Hz, warns); use lane_change.sewma_width_sec",
}
"""Options kept for backward compatibility only."""

#: Nested sections: section -> {field: section class}; listed as ``"<section>.<field>"`` in the schema.
_NESTED: dict[str, dict[str, type]] = {"kinematics": {"mp": cfg.MontaninoPunzoConfig}, "lanes": {"hmm": cfg.HmmConfig}}


def _attribute_docs(cls: type) -> dict[str, dict[str, str]]:
    """Read the field descriptions from the ``Attributes`` section of a class docstring.

    Both the Google style (``Attributes:`` with ``name (type): description`` entries, continuation lines indented
    deeper) and the NumPy style (``Attributes`` underlined with dashes, ``name : type`` lines followed by indented
    description lines) are understood.

    Args:
        cls: Class whose docstring is read.

    Returns:
        Dict ``{field name: {"type_doc": type text or "", "description": description joined into one line}}``;
        empty if the docstring has no ``Attributes`` section.
    """
    doc = inspect.getdoc(cls) or ""
    out: dict[str, dict[str, str]] = {}
    name: str | None = None
    google = re.search(r"^Attributes:\n(.*?)(?=^\S|\Z)", doc, flags=re.S | re.M)
    if google:
        lines = google.group(1).splitlines()
        indent = min((len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()), default=0)
        for line in lines:
            head = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\((.*?)\))?:\s*(.*)$", line[indent:])
            if head and len(line) - len(line.lstrip()) == indent:
                name = head.group(1)
                out[name] = {"type_doc": (head.group(2) or "").strip(), "description": head.group(3).strip()}
            elif name and line.strip():
                out[name]["description"] = (out[name]["description"] + " " + line.strip()).strip()
        return out
    m = re.search(r"^Attributes\n-+\n(.*?)(?=^\S[^\n]*\n-{3,}|\Z)", doc, flags=re.S | re.M)
    if not m:
        return {}
    for line in m.group(1).splitlines():
        numpy_head = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*(.*))?$", line)
        if numpy_head and not line.startswith(" "):
            name = numpy_head.group(1)
            out[name] = {"type_doc": (numpy_head.group(2) or "").strip(), "description": ""}
        elif name and line.strip():
            out[name]["description"] = (out[name]["description"] + " " + line.strip()).strip()
    return out


def _type_name(tp: Any) -> str:  # Any: a type, a typing construct or a string annotation
    """Return a short, readable name of a type annotation (``"float | None"``, ``"list[str]"``).

    Args:
        tp: Resolved annotation or annotation string.

    Returns:
        The type name; unions list ``None`` last, ``list`` / ``tuple`` / ``dict`` show their arguments.
    """
    if isinstance(tp, str):
        return tp
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(tp)]
        names = [_type_name(a) for a in args if a is not type(None)]
        return " | ".join(names) + (" | None" if type(None) in args else "")
    if origin in (list, tuple, dict):
        inner = ", ".join(_type_name(a) for a in typing.get_args(tp))
        return f"{origin.__name__}[{inner}]" if inner else origin.__name__
    return getattr(tp, "__name__", str(tp))


def _default(f: dataclasses.Field[Any]) -> Any:  # Any: the default of any option type
    """Return the default of a dataclass field as a plain value (a nested dataclass as a dict; None if required)."""
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        value = f.default_factory()
        return dataclasses.asdict(value) if dataclasses.is_dataclass(value) else value  # type: ignore[arg-type]  # factories return instances
    return None


def _section(name: str, cls: type) -> dict[str, Any]:
    """Build the schema entry of one configuration section.

    Args:
        name: Section name as in the schema (``"lanes"``, ``"kinematics.mp"``).
        cls: Dataclass of the section.

    Returns:
        Dict with ``class`` (class name), ``summary`` (first docstring line) and ``options``
        (``{field: {"type", "default", "description", "status", ["choices"], ["experimental_values"], ["note"]}}``;
        nested sections are left out).
    """
    docs = _attribute_docs(cls)
    hints = typing.get_type_hints(cls)
    options: dict[str, dict[str, Any]] = {}
    for f in dataclasses.fields(cls):
        if name in _NESTED and f.name in _NESTED[name]:
            continue
        d = docs.get(f.name, {})
        key = (name, f.name)
        status = "experimental" if key in EXPERIMENTAL else "obsolete" if key in OBSOLETE else "supported"
        entry: dict[str, Any] = {"type": _type_name(hints.get(f.name, f.type)), "default": _default(f),
                 "description": d.get("description", ""), "status": status}  # fmt: skip
        if key in CHOICES:
            entry["choices"] = list(CHOICES[key])
        if key in EXPERIMENTAL:
            entry["note"] = EXPERIMENTAL[key]
        if key in EXPERIMENTAL_VALUES:
            entry["experimental_values"] = list(EXPERIMENTAL_VALUES[key])
            values = EXPERIMENTAL_VALUES[key].items()
            entry["note"] = "experimental values: " + ", ".join(f"{v!r} ({d})" for v, d in values)
        if key in OBSOLETE:
            entry["note"] = OBSOLETE[key]
        options[f.name] = entry
    return {"class": cls.__name__, "summary": (inspect.getdoc(cls) or "").splitlines()[0], "options": options}


def config_schema() -> dict[str, dict[str, Any]]:
    """Return the configuration schema.

    Returns:
        ``{section: {"class", "summary", "options": {name: {"type", "default", "description", "status",
        ["choices"], ["experimental_values"], ["note"]}}}}`` for every section of
        :class:`~trajlab.config.PipelineConfig`; nested sections appear as ``"kinematics.mp"`` and
        ``"lanes.hmm"``, the top-level option ``round_decimals`` under ``"pipeline"``. ``status`` is
        ``"supported"``, ``"experimental"`` or ``"obsolete"``.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, cls in cfg.SECTIONS.items():
        out[name] = _section(name, cls)
        for sub, sub_cls in _NESTED.get(name, {}).items():
            out[f"{name}.{sub}"] = _section(f"{name}.{sub}", sub_cls)
    out["pipeline"] = {"class": "PipelineConfig", "summary": "Options of the whole pipeline.",
                       "options": {"round_decimals": {"type": "int | None", "default": 2, "status": "supported",
                                                      "description": _attribute_docs(cfg.PipelineConfig)
                                                      .get("round_decimals", {}).get("description", "")}}}  # fmt: skip
    return out


def validate_config(data: Mapping[str, Any]) -> list[str]:
    """Check a (partial) configuration dict against the schema.

    Unknown sections and options, values outside the allowed choices and the use of experimental or
    obsolete options are reported. Keys starting with ``_`` (comments) and the top-level keys ``site``, ``notes``
    and ``dataset``, which are not pipeline sections, are ignored, as in ``PipelineConfig.from_dict``.

    Args:
        data: Configuration as accepted by ``PipelineConfig.from_dict`` (e.g. a preset).

    Returns:
        Problems as strings; ``"error: ..."`` entries make ``PipelineConfig.from_dict`` fail or change the meaning,
        ``"warning: ..."`` entries flag experimental or obsolete options. Empty if the dict is valid.
    """
    schema = config_schema()
    problems: list[str] = []

    def check(section: str, values: Mapping[str, Any]) -> None:
        """Append the problems of one section (recursing into nested sections) to ``problems``.

        Args:
            section: Schema key of the section, e.g. ``"lanes"`` or ``"lanes.hmm"``.
            values: The options given for this section.
        """
        opts = schema[section]["options"]
        for key, value in values.items():
            if key.startswith("_"):
                continue
            nested = f"{section}.{key}"
            if nested in schema and isinstance(value, dict):
                check(nested, value)
                continue
            if key not in opts:
                problems.append(f"error: unknown option {nested!r}")
                continue
            o = opts[key]
            if "choices" in o and value not in o["choices"]:
                problems.append(f"error: {nested} = {value!r} is not one of {o['choices']}")
            if o["status"] != "supported" and value != o["default"]:
                problems.append(f"warning: {nested} is {o['status']} ({o.get('note', '')})")
            elif value in o.get("experimental_values", []):
                problems.append(f"warning: {nested} = {value!r} is experimental ({o.get('note', '')})")

    for section, values in data.items():
        if section.startswith("_"):
            continue
        if section == "round_decimals" or section in cfg.NON_PIPELINE_KEYS:
            continue
        if section not in schema or not isinstance(values, dict):
            problems.append(f"error: unknown section {section!r}")
            continue
        check(section, values)
    return problems
