# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Lane metrics on hand-made examples with known results (M3) and in-lane overtakings (package B)."""

import numpy as np
import pandas as pd
import pytest

from trajlab.analysis.quality import lane_metrics as lm

T0 = pd.Timestamp("2024-01-01 08:00:00", tz="UTC")


def _frame(labels: dict, dt: float = 0.1, col: str = "lane_fixed", speed: float = 25.0) -> pd.DataFrame:
    """One row per (vehicle, sample) from ``{id: [labels...]}``; pos_lon grows at ``speed`` m/s."""
    rows = []
    for vid, seq in labels.items():
        for k, lane in enumerate(seq):
            rows.append({"id": vid, "datum": T0 + pd.Timedelta(seconds=k * dt), col: lane, "pos_lon": speed * k * dt})
    return pd.DataFrame(rows)


def test_accuracy_confusion_and_sequence_accuracy():
    gt = _frame({1: [1, 1, 1, 2, 2], 2: [2, 2, 2, 2, 2]}, col="lane_gt")
    est = _frame({1: [1, 1, 2, 2, 2], 2: [2, 2, 2, 2, 2]})
    acc = lm.lane_accuracy(lm.align_labels(est, gt))
    assert acc["accuracy"] == pytest.approx(9 / 10)
    assert acc["accuracy_per_lane"] == {1: pytest.approx(2 / 3), 2: 1.0}
    assert acc["sequence_accuracy"] == 0.5
    assert acc["confusion"].loc[1, 2] == 1 and acc["confusion"].loc[2, 2] == 7


def test_unassigned_truth_is_ignored_and_missing_estimate_is_wrong():
    gt = _frame({1: [1, -1, 1, 1]}, col="lane_gt")
    est = _frame({1: [1, 1, 1, 1]}).iloc[:3]  # last row missing in the estimate
    acc = lm.lane_accuracy(lm.align_labels(est, gt))
    assert acc["n_rows"] == 3 and acc["accuracy"] == pytest.approx(2 / 3)


def test_event_matching_precision_recall_f1():
    # Truth: vehicle 1 changes 1->2 at sample 10 and 2->1 at sample 40; vehicle 2 changes 2->3 at 20.
    gt = _frame({1: [1] * 10 + [2] * 30 + [1] * 10, 2: [2] * 20 + [3] * 30}, col="lane_gt")
    # Estimate: vehicle 1 first change 0.5 s late, second missed; vehicle 2 found 2 s late (outside
    # the 1 s tolerance) -> one spurious and one missed event; plus a spurious change of vehicle 2.
    est = _frame({1: [1] * 15 + [2] * 35, 2: [2] * 40 + [3] * 10})
    ev = lm.match_events(lm.label_transitions(est), lm.label_transitions(gt, "lane_gt"), tolerance_s=1.0)
    assert (ev["tp"], ev["fp"], ev["fn"]) == (1, 1, 2)
    assert ev["precision"] == 0.5 and ev["recall"] == pytest.approx(1 / 3)
    assert ev["f1"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 2))
    assert ev["mae_s"] == pytest.approx(0.5)


def test_direction_must_match():
    gt = _frame({1: [1] * 10 + [2] * 10}, col="lane_gt")
    est = _frame({1: [3] * 10 + [2] * 10})  # same time, opposite direction
    ev = lm.match_events(lm.label_transitions(est), lm.label_transitions(gt, "lane_gt"))
    assert ev["tp"] == 0


def test_flicker_counts_undone_transitions_within_window():
    est = _frame({1: [1] * 10 + [2] * 5 + [1] * 30 + [2] * 30 + [1] * 10})  # 0.5 s back = flicker, 3 s = not
    trans = lm.label_transitions(est)
    assert len(trans) == 4
    assert lm.label_flicker(trans, window_s=2.0) == 1


def test_conflicts_and_agreement():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 1, 2, 3],
            "datum": [T0] * 3 + [T0 + pd.Timedelta(seconds=0.1)] * 3,
            "lane_fixed": [1, 1, 2, 1, 2, 2],
            "pos_lon": [100.0, 103.0, 103.0, 102.5, 105.5, 105.5],
            "length": [4.5, 4.5, 4.5, 4.5, 4.5, 4.5],
        }
    )
    hit = lm.conflict_rows(df)
    # t0: 1 and 2 in lane 1, 3 m apart < 4.5 m; t1: 2 and 3 both in lane 2 at the same position.
    assert hit.tolist() == [True, True, False, False, True, True]
    other = df.assign(lane_fixed=[1, 1, 2, 1, 1, 2])
    agree = lm.method_agreement(df, other)
    assert agree["agreement"] == pytest.approx(5 / 6)


def test_evaluate_lanes_flat_dict():
    gt = _frame({1: [1] * 10 + [2] * 10}, col="lane_gt")
    est = _frame({1: [1] * 10 + [2] * 10})
    out = lm.evaluate_lanes(est, gt.drop(columns="pos_lon"))
    assert out["accuracy"] == 1.0 and out["lc_f1"] == 1.0 and out["spurious_per_vehicle_km"] == 0.0
    assert out["transitions"] == 1


# -----------------------------------------------------------------------------
# In-lane overtakings (package B)
# -----------------------------------------------------------------------------
def _two_vehicles(lon_a, lon_b, lane_a, lane_b, dt=0.1, classes=("car", "car"), changing_b=None) -> pd.DataFrame:
    n = len(lon_a)
    t = [T0 + pd.Timedelta(seconds=k * dt) for k in range(n)]
    a = pd.DataFrame({"id": 1, "datum": t, "pos_lon": lon_a, "lane_fixed": lane_a, "class": classes[0]})
    b = pd.DataFrame({"id": 2, "datum": t, "pos_lon": lon_b, "lane_fixed": lane_b, "class": classes[1]})
    a["is_changing_lane"] = False
    b["is_changing_lane"] = False if changing_b is None else changing_b
    return pd.concat([a, b], ignore_index=True)


def test_in_lane_overtaking_is_detected_once():
    t = np.arange(0, 20, 0.1)
    fast, slow = 30.0 * t, 50.0 + 25.0 * t  # fast passes slow at t = 10 s, both in lane 1
    df = _two_vehicles(fast, slow, np.ones_like(t), np.ones_like(t))
    res = lm.in_lane_overtakings(df)
    assert res["summary"]["events"] == 1
    ev = res["events"].iloc[0]
    assert ev["id_ahead"] == 1 and ev["id_behind"] == 2 and ev["class_pair"] == "car-car"
    assert abs((ev["time"] - T0.tz_convert(None)).total_seconds() - 10.0) <= 0.1 + 1e-9
    assert res["summary"]["per_100_vehicle_km"] > 0


def test_legal_overtaking_via_adjacent_lane_gives_zero():
    t = np.arange(0, 20, 0.1)
    fast, slow = 30.0 * t, 50.0 + 25.0 * t
    lane_fast = np.where((t > 6) & (t < 14), 2, 1)  # moves to lane 2 for the overtaking
    df = _two_vehicles(fast, slow, lane_fast, np.ones_like(t))
    df.loc[df["id"] == 1, "is_changing_lane"] = ((t > 5) & (t < 7)) | ((t > 13) & (t < 15))
    assert lm.in_lane_overtakings(df)["summary"]["events"] == 0


def test_noise_around_equal_positions_gives_zero():
    rng = np.random.default_rng(0)
    t = np.arange(0, 20, 0.1)
    base = 25.0 * t
    df = _two_vehicles(base + rng.normal(0, 0.3, t.size), base + rng.normal(0, 0.3, t.size),
                       np.ones_like(t), np.ones_like(t))  # fmt: skip
    assert lm.in_lane_overtakings(df)["summary"]["events"] == 0


def test_motorcycles_are_excluded():
    t = np.arange(0, 20, 0.1)
    df = _two_vehicles(30.0 * t, 50.0 + 25.0 * t, np.ones_like(t), np.ones_like(t), classes=("motorcycle", "car"))
    assert lm.in_lane_overtakings(df)["summary"]["events"] == 0


def test_class_pairs():
    t = np.arange(0, 20, 0.1)
    df = _two_vehicles(30.0 * t, 50.0 + 25.0 * t, np.ones_like(t), np.ones_like(t), classes=("car", "Heavy Vehicle"))
    res = lm.in_lane_overtakings(df)
    assert res["summary"]["events_car-hgv"] == 1 and res["summary"]["events_car-car"] == 0
