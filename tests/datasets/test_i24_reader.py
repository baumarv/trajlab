# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""I-24 MOTION day files: the window reader, the reader of a window, the corridor and its mile markers."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from tests.datasets import i24_synthetic as S
from trajlab import conventions as C
from trajlab.datasets import i24
from trajlab.io.readers.i24_motion_day import I24_ORIGIN_MM, WINDOW_COLUMNS

pytest.importorskip("pyarrow")

START, END = "2022-11-22 07:30:20", "2022-11-22 07:31:00"
T_START, T_END = S.T0_UNIX + 20.0, S.T0_UNIX + 60.0


@pytest.fixture
def day(tmp_path):
    """The synthetic day archive and its documents."""
    docs = S.documents()
    return S.write_day_archive(tmp_path / "11-22-2022.zip", docs), docs


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    """A westbound window of the synthetic day (two minutes)."""
    return S.write_window(tmp_path_factory.mktemp("i24_reader"))


def _overlaps(doc, t0, t1):
    """Return whether a document's time span overlaps ``[t0, t1)``."""
    return doc["first_timestamp"] < t1 and doc["last_timestamp"] >= t0


def _read_points(folder):
    """Return all points of the bucket files of a window folder."""
    return pd.concat([pd.read_parquet(f) for f in sorted(folder.glob("*.parquet"))], ignore_index=True)


def test_day_reader_keeps_the_fragments_of_the_window_with_their_margin(day, tmp_path):
    archive, docs = day
    folder = i24.read_i24motion_day(archive, START, END, out_dir=tmp_path / "w", direction=-1, margin_s=5.0)
    expected = {d["_id"]["$oid"] for d in docs if d["direction"] == -1 and _overlaps(d, T_START, T_END)}
    points = _read_points(folder)
    assert set(points["id"]) == expected
    assert points["t"].between(T_START - 5.0, T_END + 5.0, inclusive="left").all()
    assert (points["in_window"] == points["t"].between(T_START, T_END, inclusive="left")).all()
    assert (points["direction"] == -1).all()
    manifest = json.loads((folder / "_window.json").read_text())
    assert manifest["documents_kept"] == len(expected) and manifest["points"] == len(points)
    assert [p.name for p in sorted(folder.glob("*.parquet"))] == manifest["files"]
    assert manifest["files"][0] == "2022-11-22T07-30-00.parquet"  # buckets of one minute, local time


def test_day_reader_without_direction_keeps_both_directions(day, tmp_path):
    archive, _ = day
    folder = i24.read_i24motion_day(archive, START, END, out_dir=tmp_path / "w")
    assert set(_read_points(folder)["direction"]) == {-1, 1}


def test_day_reader_returns_a_complete_window_without_reading_the_day_file_again(day, tmp_path):
    archive, _ = day
    out = tmp_path / "w"
    i24.read_i24motion_day(archive, START, END, out_dir=out)
    archive.unlink()
    assert i24.read_i24motion_day(archive, START, END, out_dir=out) == out


def test_day_reader_refuses_a_folder_that_holds_another_window(day, tmp_path):
    archive, _ = day
    out = tmp_path / "w"
    i24.read_i24motion_day(archive, START, END, out_dir=out)
    with pytest.raises(ValueError, match="another window"):
        i24.read_i24motion_day(archive, START, "2022-11-22 07:32", out_dir=out)


def test_day_reader_refuses_bucket_files_of_an_interrupted_run(day, tmp_path):
    archive, _ = day
    out = tmp_path / "w"
    i24.read_i24motion_day(archive, START, END, out_dir=out)
    (out / "_window.json").unlink()
    with pytest.raises(ValueError, match="interrupted"):
        i24.read_i24motion_day(archive, START, END, out_dir=out)


def test_day_reader_stops_after_the_window_when_the_order_allows_it(day, tmp_path):
    archive, docs = day
    whole = i24.read_i24motion_day(archive, START, END, out_dir=tmp_path / "all", direction=-1, order_lag_s=None)
    early = i24.read_i24motion_day(archive, START, END, out_dir=tmp_path / "early", direction=-1, order_lag_s=0.0)
    read_all = json.loads((whole / "_window.json").read_text())["documents_read"]
    read_early = json.loads((early / "_window.json").read_text())["documents_read"]
    assert read_all == len(docs)
    # stops at the first westbound document that starts after the window (the documents are not in time order)
    first_after = next(k for k, d in enumerate(docs, 1) if d["direction"] == -1 and d["first_timestamp"] > T_END)
    assert read_early == first_after < read_all


def test_day_reader_rejects_a_file_in_another_layout(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("day.json", '[{"a": 1, "first_timestamp": 1669123830, "last_timestamp": 1669123840, '
                               '"direction": -1,}]')  # fmt: skip
    with pytest.raises(ValueError, match="layout"):
        i24.read_i24motion_day(bad, START, END, out_dir=tmp_path / "w")


@pytest.mark.parametrize(
    ("start", "end", "direction", "error"),
    [
        (END, START, -1, ValueError),
        (START, END, 0, ValueError),
    ],
)
def test_day_reader_rejects_a_reversed_window_and_an_unknown_direction(day, tmp_path, start, end, direction, error):
    archive, _ = day
    with pytest.raises(error):
        i24.read_i24motion_day(archive, start, end, out_dir=tmp_path / "w", direction=direction)


def test_day_reader_names_a_missing_day_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="day archive"):
        i24.read_i24motion_day(tmp_path / "missing.zip", START, END, out_dir=tmp_path / "w")


def test_window_reader_gives_the_rows_and_values_of_the_corridor_reader(window):
    raw = i24.read_i24motion_window(window, -1)
    corridor = i24.read_i24motion_corridor(window, -1)
    assert list(raw.columns) == list(WINDOW_COLUMNS)
    expected = pd.DataFrame(corridor[list(WINDOW_COLUMNS)]).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw, expected, check_dtype=False)
    for key in ("direction", "x_origin_ft", "site", "n_lanes", "auxiliary_lane_zones"):
        assert raw.attrs[key] == corridor.attrs[key]
    assert raw.attrs["window"]["start"] == "2022-11-22 07:30:00"


def test_window_reader_names_a_folder_without_bucket_files(tmp_path):
    with pytest.raises(ValueError, match="no parquet file"):
        i24.read_i24motion_window(tmp_path, -1)


def test_corridor_reader_uses_the_fixed_origin_and_the_corridor_zones(window):
    raw = i24.read_i24motion_corridor(window)
    assert raw.attrs["direction"] == -1 and raw.attrs["site"] == "i24_wb" and raw.attrs["n_lanes"] == 4
    centre_ft = raw["x_ft"] - raw[C.LENGTH] / S.FT / 2.0  # westbound: the centre is half a length ahead (-x)
    assert np.allclose(raw[C.POS_LON], (I24_ORIGIN_MM[-1] * S.FT_PER_MILE - centre_ft) * S.FT)
    zones = i24.read_i24motion_zones(-1)
    assert raw.attrs["auxiliary_lane_zones"] == zones[["lon_start", "lon_end", "kind"]].to_dict("records")


def test_corridor_reader_asks_for_the_direction_of_a_window_with_both(day, tmp_path):
    archive, _ = day
    folder = i24.read_i24motion_day(archive, START, END, out_dir=tmp_path / "w")
    with pytest.raises(ValueError, match="direction"):
        i24.read_i24motion_corridor(folder)


@pytest.mark.parametrize("direction", [1, -1])
def test_zones_convert_from_mile_markers_with_the_fixed_origin(direction):
    zones = i24.read_i24motion_zones(direction)
    assert len(zones) > 0
    assert (zones["lon_start"] < zones["lon_end"]).all() and (zones["lon_start"] > 0).all()
    ends = np.c_[i24.compute_i24motion_pos_lon(zones["mm_start"].to_numpy(), direction),
                 i24.compute_i24motion_pos_lon(zones["mm_end"].to_numpy(), direction)]  # fmt: skip
    assert np.allclose(ends.min(axis=1), zones["lon_start"]) and np.allclose(ends.max(axis=1), zones["lon_end"])


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("x_origin_ft", [None, 59.0 * 5280.0])
def test_mile_markers_and_pos_lon_invert_each_other(direction, x_origin_ft):
    mm = np.linspace(58.7, 62.8, 9)
    pos_lon = i24.compute_i24motion_pos_lon(mm, direction, x_origin_ft=x_origin_ft)
    assert np.allclose(i24.compute_i24motion_mm(pos_lon, direction, x_origin_ft=x_origin_ft), mm)
    assert np.all(np.diff(pos_lon) * direction > 0)  # pos_lon grows in the direction of travel


@pytest.mark.parametrize("direction", [1, -1])
def test_mile_marker_60_is_316800_ft(direction):
    expected = direction * (316800.0 - I24_ORIGIN_MM[direction] * 5280.0) * S.FT
    assert float(i24.compute_i24motion_pos_lon(60.0, direction)) == pytest.approx(expected)


def test_zones_reject_an_unknown_direction():
    with pytest.raises(KeyError, match="direction"):
        i24.read_i24motion_zones(0)
