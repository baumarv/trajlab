# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""ANT 2027 recording registry: neutral keys and labels; without the private name mapping the run stops."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STEPS = ROOT / "applications" / "ant2027" / "steps"


def _run(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "TRAJLAB_PAPER_OUT": str(tmp_path / "out"), "TRAJLAB_PAPER_CACHE": str(tmp_path / "cache"),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(STEPS)])}  # fmt: skip
    return subprocess.run([sys.executable, "-c", code], cwd=STEPS, env=env, capture_output=True, text=True)


def test_labels_keep_the_campaign_order_and_directions_map_to_dir1_dir2(tmp_path):
    code = (
        "import recordings as R\n"
        "labels = list(R.CAMPAIGN_LABELS.values())\n"
        "assert labels == sorted(labels) == ['Site 1, campaign 1a', 'Site 1, campaign 1b', 'Site 2, campaign 2']\n"
        "assert R.site_name('site1', 'pos') == 'site1_dir1' and R.site_name('site2', 'neg') == 'site2_dir2'\n"
        "assert R.label('site1b_r05', 'pos') == 'site1b_r05 dir1'\n"
    )
    r = _run(code, tmp_path)
    assert r.returncode == 0, r.stderr


def test_without_the_private_mapping_the_reproduction_stops_with_the_request_message(tmp_path):
    code = "import recordings as R\nfrom pathlib import Path\nR.NAMES = Path('no_such_mapping.json')\nR.recordings()\n"
    r = _run(code, tmp_path)
    assert r.returncode != 0 and "provided on request" in r.stderr
