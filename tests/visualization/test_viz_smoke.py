# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Smoke tests of ``trajlab.visualization`` on synthetic points (no image comparison)."""

import subprocess
import sys

import pytest

pytest.importorskip("matplotlib")


def test_core_imports_without_viz():
    code = "import sys, trajlab, trajlab.analysis; assert 'matplotlib' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_site_plots_return_figures():
    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    from trajlab.visualization.plots import sites

    rng = np.random.default_rng(0)
    pts = pd.DataFrame({"pos_lon": rng.uniform(0.0, 500.0, 2000), "pos_lat": rng.normal(5.0, 1.5, 2000)})
    figs = [
        sites.lateral_density(pts, zones=[{"lon_start": 100.0, "lon_end": 250.0}]),
        sites.occupancy_profile(pts, 3.0),
    ]
    assert all(fig is not None for fig, _ in figs)
