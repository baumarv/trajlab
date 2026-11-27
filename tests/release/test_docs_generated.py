# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The generated documentation (docs/pipeline/*.md tables, docs/configuration.md) must match the code."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_generated_doc_tables_are_up_to_date():
    result = subprocess.run(
        [sys.executable, str(ROOT / "docs" / "scripts" / "make_pipeline_docs.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_configuration_doc_is_up_to_date():
    result = subprocess.run(
        [sys.executable, str(ROOT / "docs" / "scripts" / "make_config_docs.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
