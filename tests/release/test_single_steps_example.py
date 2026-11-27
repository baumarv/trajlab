# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The example of ``docs/single_steps.md`` runs without a configuration file (the docs build executes it as well)."""

import contextlib
import io
import re
import warnings
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "docs" / "single_steps.md"
#: Code blocks that markdown-exec runs during the docs build.
EXEC_BLOCK = re.compile(r'^```python exec="on"[^\n]*\n(.*?)^```', re.S | re.M)


def test_the_page_has_executed_blocks():
    assert len(EXEC_BLOCK.findall(PAGE.read_text(encoding="utf-8"))) >= 2


def test_the_example_runs_and_prints_its_results():
    namespace: dict = {}
    out = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(out):
        warnings.simplefilter("ignore")
        for code in EXEC_BLOCK.findall(PAGE.read_text(encoding="utf-8")):
            exec(compile(code, str(PAGE), "exec"), namespace)  # the blocks share one namespace, as on the page
    text = out.getvalue()
    assert "vehicles" in text and "samples per lane" in text and "lane_change" in text
    assert "trajlab.config" not in PAGE.read_text(encoding="utf-8")  # no configuration in the example
