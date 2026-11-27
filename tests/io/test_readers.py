# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Dataset readers on synthetic mini files in each dataset's format (no real data in the repository)."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from trajlab.io import readers as R


def _highd_files(folder):
    rec = pd.DataFrame(
        {"id": [1], "frameRate": [25], "upperLaneMarkings": ["8.5;12.5;16.5"], "lowerLaneMarkings": ["21.0;25.0;29.0"]}
    )
    meta = pd.DataFrame({"id": [1, 2], "class": ["Car", "Truck"], "drivingDirection": [2, 1]})
    rows = []
    for f in range(50):
        rows.append(
            {"frame": f, "id": 1, "x": 10 + 1.2 * f, "y": 26.0, "width": 4.5, "height": 1.8, "laneId": 6}
        )  # lower, outer lane
        rows.append(
            {"frame": f, "id": 2, "x": 300 - 0.9 * f, "y": 9.0, "width": 16.0, "height": 2.5, "laneId": 2}
        )  # upper, top lane
    tr = pd.DataFrame(rows)
    data = folder / "data"
    data.mkdir(parents=True)
    rec.to_csv(data / "01_recordingMeta.csv", index=False)
    meta.to_csv(data / "01_tracksMeta.csv", index=False)
    tr.to_csv(data / "01_tracks.csv", index=False)
    return folder


def test_highd_folder_and_zip_give_the_same_frame(tmp_path):
    folder = _highd_files(tmp_path / "hd")
    z = tmp_path / "hd.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in (folder / "data").iterdir():
            f.write(p, f"data/{p.name}")
    a, b = R.read_highd(1, folder, 2), R.read_highd(1, z, 2)
    pd.testing.assert_frame_equal(pd.DataFrame(a.drop(columns="geometry")), pd.DataFrame(b.drop(columns="geometry")))
    assert a.attrs["coordinates"] == "road" and a.attrs["n_lanes"] == 2
    assert a["pos_lon"].is_monotonic_increasing and a["pos_lon"].min() == 0  # along the direction of travel
    up = R.read_highd(1, folder, 1)
    assert up["class"].iloc[0] == "Truck" and up["pos_lon"].diff().dropna().gt(0).all()  # moving to -x becomes +s
    assert a["lane_gt"].iloc[0] == 1 and up["lane_gt"].iloc[0] == 1  # outermost lane of each direction = rightmost


def test_a43_reader(tmp_path):
    t = np.arange(20) * 0.1
    df = pd.DataFrame(
        {
            "tseconds": np.r_[t, t],
            "ttimestamp": [str(pd.Timestamp("2021-09-06 07:00") + pd.Timedelta(seconds=x)) for x in np.r_[t, t]],
            "ID": [1] * 20 + [2] * 20,
            "VehicleCategory": ["Passenger Car"] * 20 + ["Semi-trailer truck"] * 20,
            "Length": [4.5] * 20 + [16.5] * 20,
            "Width": [1.8] * 20 + [2.5] * 20,
            "x": np.r_[100 + 30 * t, 100 + 22 * t],
            "y": [5.5] * 20 + [1.7] * 20,
        }
    )
    p = tmp_path / "DroneDataWestToEastCSV_x.csv"
    df.to_csv(p, index=False)
    g = R.read_a43(p)
    assert set(g["class"]) == {"Car", "Truck"} and g.attrs["coordinates"] == "road"
    assert g.loc[g["class"] == "Truck", "pos_lat"].max() < g.loc[g["class"] == "Car", "pos_lat"].min()


def test_ngsim_reader_feet_lanes_and_duplicates(tmp_path):
    rows = []
    for k in range(10):
        rows.append(
            {
                "Vehicle_ID": 1,
                "Frame_ID": k,
                "Total_Frames": 10,
                "Global_Time": 1113433136100 + 100 * k,
                "Local_X": 6.0,
                "Local_Y": 100 + 5 * k,
                "Global_X": 0,
                "Global_Y": 0,
                "v_Length": 15.0,
                "v_Width": 6.0,
                "v_Class": 2,
                "v_Vel": 50,
                "v_Acc": 0,
                "Lane_ID": 1,
                "Preceding": 0,
                "Following": 0,
                "Space_Headway": 0,
                "Time_Headway": 0,
            }
        )
        rows.append({**rows[-1], "Vehicle_ID": 2, "Local_X": 80.0, "Lane_ID": 7, "v_Class": 3})
    df = pd.DataFrame(rows)
    df = pd.concat([df, df.iloc[:1]])  # NGSIM contains duplicated rows
    p = tmp_path / "i-80" / "trajectories-0400-0415.csv"
    p.parent.mkdir()
    df.to_csv(p, index=False)
    g = R.read_ngsim(p)
    assert len(g) == 20 and g.attrs["n_lanes"] == 6
    v1, v2 = g[g["id"] == 1], g[g["id"] == 2]
    assert v1["lane_gt"].iloc[0] == 6 and v2["lane_gt"].iloc[0] == 0  # leftmost HOV lane = 6, on-ramp = auxiliary
    assert v1["pos_lat"].iloc[0] > v2["pos_lat"].iloc[0]  # left of the ramp vehicle
    assert np.isclose(v1["length"].iloc[0], 15.0 * 0.3048) and np.isclose(np.diff(v1["pos_lon"])[0], 5 * 0.3048)


def test_interaction_reader_is_planar_with_orientation(tmp_path):
    rows = []
    for k in range(30):
        rows.append(
            {
                "track_id": 1,
                "frame_id": k,
                "timestamp_ms": 100 * k,
                "agent_type": "car",
                "x": 10 + k,
                "y": 5 + 0.1 * k,
                "vx": 10,
                "vy": 0,
                "psi_rad": 0,
                "length": 4.4,
                "width": 1.8,
            }
        )
        rows.append({**rows[-1], "track_id": 2, "x": 200 - k, "y": 10, "agent_type": "truck"})
    p = tmp_path / "vehicle_tracks_000.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    g = R.read_interaction(p)
    assert g.attrs["coordinates"] == "planar"
    o = g.groupby("id")["orientation"].first()
    assert o[1] == -o[2]
    assert dict(zip(g["id"], g["class"])) == {1: "Car", 2: "Truck"}


def test_registry_and_class_mapping():
    assert R.canonical_class("Semi-trailer truck") == "Truck" and R.canonical_class("Passenger Car") == "Car"
    assert R.canonical_class("spaceship") == "Other"
    with pytest.raises(KeyError):
        R.read_dataset("nope")
    assert R.read_dataset.__module__ == "trajlab.io.readers" and "rwtha43" not in R.DATASETS


def test_ngsim_txt_format(tmp_path):
    p = tmp_path / "us-101" / "trajectories-0750am-0805am.txt"
    p.parent.mkdir()
    lines = [
        f"{v} {k} 5 {1118846980200 + 100 * k} {6 + 12 * v} {50 + 4 * k} 0 0 15 6 2 40 0 {v} 0 0 0 0"
        for v in (1, 6)
        for k in range(5)
    ]
    p.write_text("\n".join(lines) + "\n")
    g = R.read_ngsim(p)
    assert g.attrs["site"] == "us-101" and len(g) == 10
    assert dict(g.groupby("id")["lane_gt"].first()) == {1: 5, 6: 0}  # US-101: lane 6 = auxiliary


def test_dlrht_reader_from_zip_with_bbox(tmp_path):
    rows = []
    for k in range(40):
        ts = str(pd.Timestamp("2024-10-07 06:00:00", tz="UTC") + pd.Timedelta(milliseconds=50 * k))
        for vid, x0, v, probs in ((11, 616500.0, 30.0, (0.9, 0.1, 0.0)), (12, 617500.0, -25.0, (0.1, 0.2, 0.7))):
            rows.append(
                {
                    "timestamp": ts,
                    "id": vid,
                    "center_easting": x0 + v * 0.05 * k,
                    "center_northing": 5793300.0 + 0.5 * k,
                    "dimension_length": 4.6 if vid == 11 else 16.0,
                    "dimension_width": 1.9,
                    "dimension_height": 1.5,
                    "classifications_car": probs[0],
                    "classifications_van": probs[1],
                    "classifications_truck": probs[2],
                }
            )
    csv = "DLR-Highway-Traffic-dataset_v1-1-1/raw_data/trajectories/trajectories_241007-060000_241007-060500.csv"
    z = tmp_path / "dlr.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(csv, pd.DataFrame(rows).to_csv(index=False))
    assert R.dlrht_files(z) == [csv]
    g = R.read_dataset("dlrht", z, csv)
    assert dict(g.groupby("id")["class"].first()) == {11: "Car", 12: "Truck"}
    assert g.attrs["coordinates"] == "planar" and str(g.crs) == "EPSG:32632"
    assert g.groupby("id")["orientation"].first().prod() == -1
    assert R.read_dlrht(z, csv, bbox=(616000, 5793000, 617000, 5794000))["id"].unique().tolist() == [11]


XODR = """<?xml version="1.0" encoding="utf-8"?>
<OpenDRIVE xmlns="http://www.opendrive.org"><road id="0" length="300"><lanes><laneSection s="0">
<left><lane id="1" type="shoulder"/><lane id="2" type="driving"/><lane id="3" type="driving"/></left>
<center><lane id="0" type="driving"/></center>
<right><lane id="-1" type="shoulder"/><lane id="-2" type="driving"/><lane id="-3" type="driving"/>
<lane id="-4" type="onRamp"/></right>
</laneSection></lanes></road></OpenDRIVE>"""


def test_automatum_reader_and_lane_types(tmp_path):
    import json

    (tmp_path / "staticWorld.xodr").write_text(XODR, encoding="utf-8")
    assert R.automatum_lane_types(tmp_path / "staticWorld.xodr") == {
        (0, 1): -1,
        (0, 2): 2,
        (0, 3): 1,
        (0, -1): -1,
        (0, -2): 2,
        (0, -3): 1,
        (0, -4): 0,
    }
    t = list(np.arange(30) / 29.97)
    objs = [
        {
            "UUID": "a",
            "length": 4.5,
            "width": 1.8,
            "objType": "car",
            "time": t,
            "x_vec": [10 + 1.0 * k for k in range(30)],
            "y_vec": [5.0] * 30,
            "lane_id_vec": [-3] * 30,
            "road_id_vec": [0] * 30,
        },
        {
            "UUID": "b",
            "length": 16.0,
            "width": 2.5,
            "objType": "truck",
            "time": t,
            "x_vec": [200 - 0.8 * k for k in range(30)],
            "y_vec": [15.0] * 30,
            "lane_id_vec": [3] * 30,
            "road_id_vec": [0] * 30,
        },
    ]
    world = {"UTM-ReferencePoint": "673705.9, 5429831.5, U, 32", "objects": objs}
    (tmp_path / "dynamicWorld.json").write_text(json.dumps(world), encoding="utf-8")
    g = R.read_dataset("automatum", tmp_path)
    assert str(g.crs) == "EPSG:32632" and g["utm_x"].min() > 673700
    assert dict(g.groupby("id")["lane_gt"].first()) == {0: 1, 1: 1} and dict(g.groupby("id")["class"].first()) == {
        0: "Car",
        1: "Truck",
    }
    assert len(R.read_automatum(tmp_path, time_window_s=(0, 0.5))) == 2 * 15
    # cache: the second read comes from the parquet, same rows; the time window applies to the cached frame too
    cache = tmp_path / "cache"
    first = R.read_automatum(tmp_path, cache_dir=cache)
    assert (cache / f"{tmp_path.name}_raw.parquet").exists()
    (tmp_path / "dynamicWorld.json").unlink()
    again = R.read_automatum(tmp_path, cache_dir=cache)
    assert len(again) == len(first) == 60
    assert len(R.read_automatum(tmp_path, time_window_s=(0, 0.5), cache_dir=cache)) == 2 * 15


def test_ute_reader(tmp_path):
    p = tmp_path / "frenet-up.xlsx"
    with pd.ExcelWriter(p, engine="openpyxl") as w:
        for lane, length in ((1, 4.5), (2, 12.0)):
            k = np.arange(10)
            pd.DataFrame(
                {
                    "vehicleID": lane,
                    "laneID": lane,
                    "time(s)": k / 30,
                    "longitudinalDistance(m)": 300 - 1.0 * k,
                    "distanceToUpperLaneLine(m)": 1.75,
                    "distanceToLowerLaneLine(m)": 1.75,
                    "speed(km/h)": 100,
                    "acceleration(m/s^2)": 0,
                    "vehicleLength(m)": length,
                    "vehicleWidth(m)": 2.0,
                }
            ).to_excel(w, sheet_name=f"lane{lane}", index=False)
    g = R.read_ute(p)
    assert g.attrs["n_lanes"] == 2 and g["pos_lon"].groupby(g["id"]).apply(lambda s: s.is_monotonic_increasing).all()
    assert dict(g.groupby("id")["pos_lat"].first().round(2)) == {1: 0.0, 2: 3.5}  # shifted to start at 0
    assert dict(g.groupby("id")["class"].first()) == {1: "Car", 2: "Truck"}


def _ute_csv(tmp_path, columns):
    """A frenet.csv with lanes 1-3 of one direction and lane 9 of the other; vehicle 1 changes from lane 3 to 2,
    vehicles 2, 3, 5 keep to the centre of lanes 1, 2, 3."""
    rows = []
    for k in range(100):  # vehicle 1: lane 3 (ramp) -> lane 2 at 0.9 m/s lateral, across a 3.6 m step
        y = 1.0 - 0.03 * k  # position relative to lane 3's centre line, which lies 3.6 m from lane 2's
        lane, lat = (3, y) if y > -1.8 else (2, y + 3.6)
        rows.append(
            {
                "vehicleID": 1,
                "laneID": lane,
                "time(s)": k / 30,
                "lateralDistance(m)": lat,
                "longitudinalDistance(m)": 10.0 + k,
                "vehicleLength(m)": 4.5,
                "vehicleWidth(m)": 1.8,
            }
        )
    for vid, lane in ((2, 1), (3, 2), (4, 9), (5, 3)):
        for k in range(20):
            rows.append(
                {
                    "vehicleID": vid,
                    "laneID": lane,
                    "time(s)": k / 30,
                    "lateralDistance(m)": 0.0,
                    "longitudinalDistance(m)": 5.0 + k,
                    "vehicleLength(m)": 12.0 if vid == 2 else 4.5,
                    "vehicleWidth(m)": 1.8,
                }
            )
    p = tmp_path / "frenet.csv"
    pd.DataFrame(rows)[columns].to_csv(p, index=False)
    return p


def test_ute_csv_reader_places_lanes_from_lane_change_jumps(tmp_path):
    columns = [
        "frame",
        "vehicleID",
        "laneID",
        "time(s)",
        "lateralDistance(m)",
        "longitudinalDistance(m)",
        "vehicleLength(m)",
        "vehicleWidth(m)",
    ]
    p = _ute_csv(tmp_path, [c for c in columns if c != "frame"])
    # lane 3 is the auxiliary lane, 2 the target lane, 1 the next one; lane 9 belongs to the other direction
    g = R.read_ute(p, lanes=[1, 2, 3], lane_gt={3: 0, 2: 1, 1: 2})
    assert set(g["id"]) == {1, 2, 3, 5}
    assert dict(g.groupby("lane_provider")["lane_gt"].first()) == {1: 2, 2: 1, 3: 0}
    centre = g[g["id"] != 1].groupby("lane_gt")["pos_lat"].median()
    assert centre.is_monotonic_increasing  # oriented to the left, with the internal lane numbers
    assert abs((centre[1] - centre[0]) - 3.6) < 0.05  # the step measured at the lane change
    v1 = g[g["id"] == 1].sort_values("datum")["pos_lat"].to_numpy()
    # continuous across the change: the step is measured from one pair of samples, so it is short by one sample's move
    assert np.all(np.diff(v1) >= 0) and np.allclose(np.diff(v1), 0.03, atol=0.035)
    assert g.attrs["n_lanes"] == 2 and dict(g.groupby("id")["class"].first())[2] == "Truck"


def test_ute_csv_reader_keeps_unnamed_lanes_as_minus_one(tmp_path):
    p = _ute_csv(
        tmp_path,
        [
            "vehicleID",
            "laneID",
            "time(s)",
            "lateralDistance(m)",
            "longitudinalDistance(m)",
            "vehicleLength(m)",
            "vehicleWidth(m)",
        ],
    )
    g = R.read_ute(p, lanes=[1, 2, 3], lane_gt={2: 1, 1: 2})
    assert (g.loc[g["lane_provider"] == 3, "lane_gt"] == -1).all()


def test_ute_csv_reader_drops_rows_without_a_position(tmp_path):
    columns = [
        "vehicleID",
        "laneID",
        "time(s)",
        "lateralDistance(m)",
        "longitudinalDistance(m)",
        "vehicleLength(m)",
        "vehicleWidth(m)",
    ]
    p = _ute_csv(tmp_path, columns)
    df = pd.read_csv(p)
    df.loc[5, "lateralDistance(m)"] = np.nan
    df.to_csv(p, index=False)
    g = R.read_ute(p, lanes=[1, 2, 3])
    assert len(g) == len(df[df["laneID"] != 9]) - 1 and g["pos_lat"].notna().all()


def test_ngsim_relabelled_adapter_with_a_column_map(tmp_path):
    p = tmp_path / "cl.csv"
    pd.DataFrame({"veh": [1, 1, 2, 2], "t_s": [0.0, 0.1, 0.0, 0.1], "y_ft": [100.0, 105.0, 50.0, 55.0],
                  "lane_new": [1, 1, 7, 7]}).to_csv(p, index=False)  # fmt: skip
    cols = {"id": "veh", "time": "t_s", "lon": "y_ft", "lat": "none", "lane": "lane_new"}
    g = R.read_dataset("coifmanli", p, columns=cols, time_unit="s")
    assert g.attrs["coordinates"] == "labels only" and g["pos_lat"].isna().all()
    assert dict(g.groupby("id")["lane_gt"].first()) == {1: 6, 2: 0}
    with pytest.raises(KeyError):
        R.read_ngsim_relabelled(p)  # NGSIM default names missing


def test_i24motion_reader_signs_centre_and_time():
    t0 = 1669118400.0  # 2022-11-22 12:00 UTC = 06:00 CST
    rows = []
    for oid, d, y, cls in (("a", 1, -30.0, 0), ("b", -1, 30.0, 4)):
        for k in range(5):
            rows.append(
                {
                    "id": oid,
                    "t": t0 + 0.04 * k,
                    "x": 316800.0 + d * 100.0 * k,
                    "y": y,
                    "direction": d,
                    "length_ft": 20.0,
                    "width_ft": 6.0,
                    "height_ft": 5.0,
                    "coarse_class": cls,
                    "flags": "Lost",
                    "n_fragments": 1,
                }
            )
    df = pd.DataFrame(rows)
    df.attrs["mm"] = [59.0, 61.0]
    eb = R.read_i24motion(df, direction=1)
    wb = R.read_dataset("I-24", df, direction=-1)
    for g in (eb, wb):
        assert g.attrs["coordinates"] == "road"
        assert np.all(np.diff(g["pos_lon"].to_numpy()) > 0)  # increases with travel
        assert g["datum"].iloc[0] == pd.Timestamp("2022-11-22 06:00:00")
    # back centre -> centre (+10 ft along travel), origin at the MM range start in the direction of travel
    assert eb["pos_lon"].iloc[0] == pytest.approx((316810.0 - 59.0 * 5280) * R.FT)
    assert wb["pos_lon"].iloc[0] == pytest.approx((61.0 * 5280 - 316790.0) * R.FT)
    # lateral: positive to the left, fixed offset; both 30 ft right of the median -> same pos_lat
    assert eb["pos_lat"].iloc[0] == pytest.approx(wb["pos_lat"].iloc[0]) == pytest.approx(100.0 * R.FT)
    assert eb["class"].iloc[0] == "Car" and wb["class"].iloc[0] == "Truck"
    assert eb["length"].iloc[0] == pytest.approx(20.0 * R.FT)
    with pytest.raises(ValueError):
        R.read_i24motion(df)


def test_mona_reader_drops_corrupt_positions(tmp_path):
    n = 40
    df = pd.DataFrame(
        {
            "track_id": np.repeat([1, 2], n // 2),
            "timestamp_ms": np.tile(np.arange(n // 2) * 40, 2),
            "agent_type": "car",
            "x": np.r_[np.linspace(0, 50, n // 2), np.linspace(0, 50, n // 2)],
            "y": np.r_[np.zeros(n // 2), np.full(n // 2, 3.5)],
            "length": 4.5,
            "width": 1.8,
        }
    )
    df.loc[3, "x"] = np.nan
    df.loc[7, "x"] = 1.5e308
    folder = tmp_path / "merge_001"
    folder.mkdir()
    df.to_parquet(folder / "trajectories.parquet")
    g = R.read_mona(folder / "trajectories.parquet")
    assert len(g) == n - 2
    assert np.isfinite(g.geometry.x).all() and g.geometry.x.abs().max() < 1000


def test_exid_reader_drops_samples_without_lanelet(tmp_path):
    from trajlab.io.readers import read_exid

    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"locationId": [1], "frameRate": [25.0], "xUtmOrigin": [0.0], "yUtmOrigin": [0.0]}).to_csv(
        data / "46_recordingMeta.csv", index=False
    )
    pd.DataFrame({"trackId": [1], "length": [4.5], "width": [1.8], "class": ["car"]}).to_csv(
        data / "46_tracksMeta.csv", index=False
    )
    tr = pd.DataFrame(
        {
            "trackId": 1,
            "frame": np.arange(10),
            "xCenter": np.arange(10.0),
            "yCenter": 0.0,
            "laneletId": 5.0,
            "laneChange": 0.0,
        }
    )
    tr.loc[4, "laneletId"] = np.nan
    tr.to_csv(data / "46_tracks.csv", index=False)
    g = read_exid(46, tmp_path)
    assert len(g) == 9
