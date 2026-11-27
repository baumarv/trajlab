# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Generates the I/O and configuration tables of the step documents in ``docs/pipeline/``.

The tables come from the code itself, so they cannot drift from it:

* **I/O**: ``trajlab.processing.pipeline.PIPELINE_STEPS`` (``requires``, ``produces``,
  ``extra_outputs`` of every step);
* **configuration**: the config dataclasses of ``trajlab.config`` (field, default, and the
  description from the NumPy-style ``Attributes`` section of the class docstring).

Each step document contains blocks delimited by

    <!-- BEGIN GENERATED: io <step> [<step> ...] -->  ...  <!-- END GENERATED -->
    <!-- BEGIN GENERATED: config <section>[.<nested>] -->  ...  <!-- END GENERATED -->

which this script rewrites. ``python docs/scripts/make_pipeline_docs.py`` updates the files;
``--check`` exits with 1 if a block is out of date (used by ``tests/release/test_docs_generated.py``).
"""

import argparse
import dataclasses
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import trajlab  # noqa: E402
from trajlab import config as cfg  # noqa: E402
from trajlab.processing.pipeline import PIPELINE_STEPS  # noqa: E402

DOCS = ROOT / "docs" / "pipeline"
BLOCK = re.compile(r"(<!-- BEGIN GENERATED: (\w+) ([^>]*?) -->\n)(.*?)(<!-- END GENERATED -->)", re.S)
NESTED = {"kinematics.mp": cfg.MontaninoPunzoConfig, "lanes.hmm": cfg.HmmConfig}


def attribute_docs(klass) -> dict:
    """``{field: description}`` from the NumPy-style ``Attributes`` section of a class docstring."""
    from trajlab.config.schema import _attribute_docs

    return {k: v["description"] for k, v in _attribute_docs(klass).items()}


def _default(field) -> str:
    if field.default is not dataclasses.MISSING:
        value = field.default
    elif field.default_factory is not dataclasses.MISSING:
        value = field.default_factory()
    else:
        return "required"
    if dataclasses.is_dataclass(value):
        return "*(section)*"
    if isinstance(value, float):
        return f"{value:g}"
    return repr(value) if not isinstance(value, list) else ("[]" if not value else repr(value))


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def config_table(section: str) -> str:
    klass = NESTED.get(section) or cfg.SECTIONS[section]
    docs = attribute_docs(klass)
    rows = ["| Parameter | Default | Description |", "|---|---|---|"]
    for f in dataclasses.fields(klass):
        if f.name.startswith("_"):
            continue
        desc = docs.get(f.name, "")
        desc = re.sub(r"\s*Defaults? to [^()]*?\.$", "", desc).strip()  # the default is in its own column
        desc = desc.replace("``", "`")
        rows.append(f"| `{section}.{f.name}` | `{_default(f)}` | {_escape(desc)} |")
    return "\n".join(rows) + "\n"


def io_table(names: list) -> str:
    steps = {s.name: s for s in PIPELINE_STEPS}
    rows = ["| Pipeline step | Requires columns | Produces columns | Further output columns |", "|---|---|---|---|"]
    for n in names:
        s = steps[n]
        fmt = lambda cols: ", ".join(f"`{c}`" for c in cols) if cols else "—"  # noqa: E731
        rows.append(f"| `{n}` | {fmt(s.requires)} | {fmt(s.produces)} | {fmt(getattr(s, 'extra_outputs', ()))} |")
    return "\n".join(rows) + "\n"


def render(kind: str, args: str) -> str:
    if kind == "io":
        return io_table(args.split())
    if kind == "config":
        return config_table(args.strip())
    if kind == "steps":
        order = " → ".join(f"`{s.name}`" for s in PIPELINE_STEPS)
        return f"Execution order (`trajlab.processing.pipeline.PIPELINE_STEPS`): {order}\n"
    raise ValueError(kind)


def update(text: str) -> str:
    return BLOCK.sub(lambda m: m.group(1) + render(m.group(2), m.group(3)) + m.group(5), text)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="exit 1 if a generated block is out of date")
    args = parser.parse_args()
    stale = []
    for path in sorted(DOCS.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        new = update(text)
        if new != text:
            stale.append(path.name)
            if not args.check:
                path.write_text(new, encoding="utf-8", newline="\n")
    if args.check and stale:
        print("out of date:", ", ".join(stale), "- run python docs/scripts/make_pipeline_docs.py")
        return 1
    print(("updated: " if stale else "up to date") + ", ".join(stale))
    return 0


if __name__ == "__main__":
    _ = trajlab  # imported for side effects (package configuration)
    sys.exit(main())
