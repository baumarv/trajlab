# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""UTE reader defaults: interpolated lane profile and automatic lane-line convention.

The synthetic test needs no data. The jump tests read one workbook site (SQM-N-4 up) and one CSV site (RML-7) from
the data share (``TRAJLAB_UTE_DIR``) and are skipped without it: the median lateral step at a provider lane switch must
stay below 0.1 m with the defaults.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trajlab.io import readers as R
from trajlab import env as tl_env
from trajlab.config.loader import load_site


def _switch_steps(g: pd.DataFrame) -> np.ndarray:
    g = g.sort_values(["id", "datum"])
    same = g["id"].to_numpy()[1:] == g["id"].to_numpy()[:-1]
    switch = same & (g["lane_provider"].to_numpy()[1:] != g["lane_provider"].to_numpy()[:-1])
    return np.abs(np.diff(g["pos_lat"].to_numpy()))[switch]


def _workbook(tmp_path, inverted: bool):
    """Two 3.5-m lanes; vehicle 1 drifts from lane 1 to lane 2 at 0.5 m/s. ``inverted``: the column called
    ``distanceToLowerLaneLine`` is measured from the line on the side of the higher lane id (as on SQM-N-4)."""
    k = np.arange(300)
    y = 1.0 + 0.5 * k / 30  # true lateral position, lane 1 = [0, 3.5), lane 2 = [3.5, 7)
    lane = np.where(y < 3.5, 1, 2)
    to_low = y - 3.5 * (lane - 1)
    to_up = 3.5 - to_low
    low, up = (to_up, to_low) if inverted else (to_low, to_up)
    df = pd.DataFrame({"vehicleID": 1, "laneID": lane, "time(s)": k / 30, "longitudinalDistance(m)": 10.0 + k,
                       "distanceToUpperLaneLine(m)": up, "distanceToLowerLaneLine(m)": low, "vehicleLength(m)": 4.5,
                       "vehicleWidth(m)": 1.8})  # fmt: skip
    p = tmp_path / "frenet-up.xlsx"
    with pd.ExcelWriter(p, engine="openpyxl") as w:
        for ln in (1, 2):
            df[df["laneID"] == ln].to_excel(w, sheet_name=f"lane{ln}", index=False)
    return p


@pytest.mark.parametrize("inverted", [False, True])
def test_auto_lower_edge_picks_the_convention_without_switch_jumps(tmp_path, inverted):
    g = R.read_ute(_workbook(tmp_path, inverted), lane_offsets="constant")
    assert _switch_steps(g).max() < 0.1
    assert np.all(
        np.diff(g.sort_values("datum")["pos_lat"].to_numpy()) * np.sign(g["pos_lat"].iloc[-1] - g["pos_lat"].iloc[0])
        > -0.1
    )
    wrong = R.read_ute(
        _workbook(tmp_path, inverted), lane_offsets="constant", lower_edge="up" if not inverted else "low"
    )
    assert _switch_steps(wrong).max() > 3.0  # the other convention jumps by about two lane widths


def _real(site: str) -> pd.DataFrame:
    root = Path(tl_env.get("TRAJLAB_UTE_DIR")) if tl_env.get("TRAJLAB_UTE_DIR") else None
    s = load_site("ute")["sites"][site]
    if root is None or not (root / s["file"]).exists():
        pytest.skip("UTE data share not available")
    return R.read_ute(root / s["file"], lanes=s["lanes"], lane_gt={int(k): int(v) for k, v in s["lane_gt"].items()})


@pytest.mark.parametrize("site", ["SQM-N-4 up", "RML-7"])
def test_default_reader_has_no_jumps_at_lane_switches_on_real_sites(site):
    steps = _switch_steps(_real(site))
    assert len(steps) > 100
    assert np.median(steps) < 0.1


def test_auto_lower_edge_warns_without_lane_switches(tmp_path, caplog):
    """No lane switch: both conventions give no step, the choice is ambiguous and logged as a warning."""
    k = np.arange(100)
    df = pd.DataFrame({"vehicleID": 1, "laneID": 1, "time(s)": k / 30, "longitudinalDistance(m)": 10.0 + k,
                       "distanceToUpperLaneLine(m)": 1.5, "distanceToLowerLaneLine(m)": 2.0, "vehicleLength(m)": 4.5,
                       "vehicleWidth(m)": 1.8})  # fmt: skip
    p = tmp_path / "frenet-up.xlsx"
    with pd.ExcelWriter(p, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="lane1", index=False)
    with caplog.at_level("WARNING"):
        g = R.read_ute(p, lane_offsets="constant")
    assert "ambiguous" in caplog.text
    assert g.attrs["lower_edge_auto"]["lower_edge"] in ("low", "up")


def test_auto_lower_edge_records_both_steps(tmp_path):
    g = R.read_ute(_workbook(tmp_path, True), lane_offsets="constant")
    note = g.attrs["lower_edge_auto"]
    assert note["lower_edge"] == "up" and note["switch_step_up_m"] < 0.1 < note["switch_step_low_m"]
