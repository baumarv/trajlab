# Dataset readers

`trajlab.readers` converts one recording of a public trajectory dataset into the
pipeline's input format. The readers return **raw positions only**, never the dataset's own speeds or
accelerations, so every dataset is processed the same way. They read zip archives in place and
extract nothing.

None of these datasets may be redistributed. Keep raw and derived data local and respect each
dataset's license.

## Quick start

```python
import trajlab
from trajlab import readers

# Road-aligned dataset: one travel direction, no reference line needed.
gdf = readers.read_dataset("highd", 1, "path/to/highD.zip", direction=2)
cfg = trajlab.PipelineConfig.from_dict({"lanes": {"n_main_lanes": gdf.attrs["n_lanes"]}})
out = trajlab.run_pipeline(gdf, None, cfg)

# Planar dataset: choose a direction and a reference line (extracted, or supplied, e.g. from OSM).
raw = readers.read_dataset("interaction", "path/to/INTERACTION/vehicle_tracks_000.csv")
ref = readers.reference_line(raw, direction=+1)
out = trajlab.run_pipeline(raw[raw["orientation"] == 1], ref, cfg)
```

`read_dataset(name, *args, **kwargs)` dispatches by name (case-insensitive; spaces and hyphens are
ignored) and passes the arguments to the reader:

| Name (aliases) | Reader |
|---|---|
| `highd` | `read_highd` |
| `exid` | `read_exid` (from `trajlab.evaluation.datasets`, classes made canonical) |
| `a43` (`rwtha43`) | `read_a43` |
| `ngsim` | `read_ngsim` |
| `ngsim_reconstructed` (`ngsimreconstructed`) | `read_ngsim_reconstructed` |
| `ngsim_relabelled` (`ngsimrelabelled`, `coifmanli`) | `read_ngsim_relabelled` |
| `interaction` | `read_interaction` |
| `mona` | `read_mona` |
| `dlrht` (`dlr`) | `read_dlrht` |
| `automatum` | `read_automatum` |
| `ute` (`ubiquitoustrafficeyes`) | `read_ute` |
| `i24motion` (`i24`) | `read_i24motion` |

The source of each dataset and the paper to cite are listed under [Sources and citations](#sources-and-citations).

## Common output

Every reader returns a GeoDataFrame of one recording, sorted by `id` and `datum`, with:

| Column | Content |
|---|---|
| `id` | Vehicle ID (int). |
| `datum` | Time stamp (datetime64). Datasets without absolute time get a fixed base time plus the recording time. |
| `class` | Canonical class: `Car`, `Van`, `Truck`, `Bus`, `Motorcycle`, `Other`. |
| `class_provider` | The dataset's own class label. |
| `length`, `width` | Vehicle dimensions in m, where available. |
| `lane_gt` | Lane ground truth, where the dataset has lane IDs, in the pipeline's convention: 1 = rightmost main lane, increasing to the left; 0 = auxiliary lane; −1 = not evaluated (for example ramps leaving the carriageway). |
| `lane_provider` | The dataset's raw lane ID. |

Class mapping (provider label, case-insensitive → canonical): car, passenger car, auto, automobile,
carwithtrailer → `Car`; van, medium vehicle, light truck → `Van`; truck, heavy vehicle,
semi-trailer truck, trailer, hgv → `Truck`; bus → `Bus`; motorcycle, motorbike → `Motorcycle`;
bicycle, pedestrian, pedestrian/bicycle and unknown labels → `Other`. The perspective correction treats `Truck` and `Bus`
as heavy vehicles; `Van`, `Other`, and `Car` count as cars there. The lane-geometry fit of Step 4 uses
only rows whose class is `Car` (all rows if a window has too few). Filter out `Other` (pedestrians,
bicycles) if the dataset contains them.

There are two kinds of coordinates (`gdf.attrs["coordinates"]`):

* **Road-aligned** (`"road"`; highD, RWTH A43, NGSIM, UTE, I-24 MOTION): `pos_lon` (m, along the direction of
  travel, starting at 0) and `pos_lat` (m, positive to the left, starting at 0). `geometry` is
  Point(`pos_lon`, `pos_lat`) without a CRS. Pass the frame of one travel direction with
  `ref_line=None`; the projection step is skipped because `pos_lon` and `pos_lat` exist. The
  alignment then moves the right road edge to the lane-1 center as usual.
* **Planar** (`"planar"`; exiD, INTERACTION, MONA, DLR Highway Traffic, AUTOMATUM): UTM
  or local x/y in m as `geometry`, plus `orientation` (+1 / −1, the sign of each track's displacement
  along the principal axis of all positions). Choose one direction, build a reference line with
  `readers.reference_line(gdf, direction)` (wraps `estimate_ref_lines` with a 0.75 m RMS tolerance)
  or supply one, and pass both to the pipeline. For curved sections, supply the line.

Further metadata is in `gdf.attrs`: `source`, `frame_rate`, and per reader `n_lanes`,
`auxiliary_lane_zones`, `recording`, `direction`, `site`, `lane_widths_m`.

## Site configuration

The pipeline does not detect the number of lanes or auxiliary lanes. Each run needs at least

```python
{"lanes": {"n_main_lanes": N, "auxiliary_lane_zones": [{"lon_start": s0, "lon_end": s1, "kind": "on_ramp"}]}}
```

with zones in `pos_lon` meters of the processed direction; `kind` is one of `on_ramp`, `off_ramp`,
`acceleration`, `deceleration`, `weaving`. Where the number of main lanes changes, add `lane_count_zones`
(`lon_start`, `lon_end`, `n_lanes`, `side`, `taper_m`). Without an auxiliary-lane zone the auxiliary
lane is counted as lane 1 and all lanes shift by one in that section. Estimating the lane count from
the lateral spread of the cars fails on merges, urban sections, and ramps; take it from the dataset's
map where one exists.

Perspective correction: for top-down drone datasets (highD, exiD) the heavy-vehicle offset is close
to zero. If you use the per-view correction there, set `perspective.view_robust_reading = True` and
`perspective.view_max_abs_delta_m = 2`. For oblique or roadside cameras (NGSIM, DLR Highway Traffic,
RWTH A43) the offset is larger; check the result (see [limitations.md](limitations.md)). Without
vehicle classes (UTE), do not use the correction.

## Configuration files

Three kinds of files describe a dataset; all ship with the package and load without data:

* a **dataset file** `trajlab/config/datasets/<name>.yaml` (`trajlab.config.load_dataset`): reader, environment
  variable of the data location, frame rate, where the lanes come from, speed limit, license;
* a **site file** `trajlab/config/sites/<name>.yaml` (`trajlab.config.load_site`) where the reader does not report the
  lane layout: number of main lanes, auxiliary-lane and lane-count zones under `pipeline`, for
  `trajlab.config.site_pipeline_config`. Readers of datasets with a known layout (highD, NGSIM) report it in
  `attrs` instead (`trajlab.site_config_from_attrs`);
* a **preset** `trajlab/config/presets/<name>.yaml` (`trajlab.load_preset`): the processing chain for a kind of
  recording.

| Dataset | Read one recording | Site settings | Preset |
|---|---|---|---|
| highD | `gdf = trajlab.read_dataset("highd", 1, "path/to/highD.zip", direction=2)` | `site_config_from_attrs(gdf)` | `drone_topdown` |
| exiD | `raw = trajlab.read_dataset("exid", 0, "path/to/exiD")` | per location: `n_main_lanes` and zones from the map | `drone_topdown` |
| RWTH A43 | `gdf = trajlab.read_dataset("a43", "path/to/DroneDataEastToWestCSV_220725.csv")` | site file `a43` | – |
| NGSIM | `gdf = trajlab.read_dataset("ngsim", "path/to/trajectories-0400-0415.txt")` | `site_config_from_attrs(gdf)`, or site files `ngsim_i80`, `ngsim_us101` (with the ramps) | `roadside_camera`, or `ngsim` (experimental) with the site files |
| INTERACTION | `raw = trajlab.read_dataset("interaction", "path/to/vehicle_tracks_000.csv")` | site file `interaction_zs` (`n_main_lanes`, no `pipeline` section) | – |
| MONA | `raw = trajlab.read_dataset("mona", "path/to/trajectories.parquet")` | site file `mona_merge` | – |
| DLR HT | `raw = trajlab.read_dataset("dlrht", "path/to/DLR-HT.zip", files)` | none shipped | `roadside_camera` |
| AUTOMATUM | `raw = trajlab.read_dataset("automatum", "path/to/site_folder")` | site file `automatum` | – |
| UTE | `raw = trajlab.read_dataset("ute", "path/to/frenet.csv")` | site file `ute` (no `pipeline` section) | – |
| I-24 MOTION | `raw = trajlab.read_dataset("i24motion", "path/to/sample.parquet", direction=-1)` | site files `i24_wb_mm59_28`, `i24_wb_mm62_29` | – |

A dash means that no preset is recommended yet; start from `default` and check the result. Road-aligned readers
(highD, A43, NGSIM) need no reference line, `trajlab.run_pipeline(gdf, None, config)`; for planar readers, build one
per direction as in the quick start. With the site settings and the preset:

```python
config = trajlab.load_preset("roadside_camera", site=trajlab.site_config_from_attrs(gdf))
out = trajlab.run_pipeline(gdf, None, config)
```

The complete NGSIM run, from reading to the lane-change table, is shown in
[Example: lane assignment and lane changes on NGSIM](examples/ngsim_lane_changes.md).

A new dataset needs a reader (a function that returns the [common output](#common-output)), a dataset file and,
unless the reader reports the lane layout, a site file; copy the files of a similar dataset. The presets are
starting points: [Adapting the configuration to a dataset](adapting_configuration.md) lists what to check.

## Readers

### highD

`read_highd(recording, source, direction, base_timestamp=...)`

* **Input:** the highD zip (read in place) or the folder that contains `data/` with
  `XX_recordingMeta.csv`, `XX_tracksMeta.csv`, `XX_tracks.csv` (`recording` 1–60). Example:
  `read_highd(1, "path/to/highD.zip", direction=2)`.
* **Direction:** highD `drivingDirection` (1 = upper half, moving toward −x; 2 = lower half, moving
  toward +x). Each call returns one direction.
* **Coordinates:** road-aligned. highD gives the upper-left corner of the bounding box; the reader
  uses the box center. `pos_lon`/`pos_lat` are oriented so that `pos_lon` increases with travel and
  `pos_lat` is positive to the left.
* **Time:** frames at the recording's frame rate (25 Hz) from a fixed base time; each recording is
  offset by whole days so that recordings do not share timestamps.
* **Classes:** `Car`, `Truck` (highD class labels).
* **Lanes:** `lane_gt` from `laneId`, renumbered from the right of the travel direction.
  `attrs["n_lanes"]` is the number of lanes from the lane markings of that direction.
* **Site configuration:** `n_main_lanes = gdf.attrs["n_lanes"]`. Some locations have an on-ramp lane
  (one location's first view counted it as lane 1 in the per-view reading); configure its zone.

### exiD

`read_exid(recording_id, base_dir=None, base_timestamp=...)` (via `read_dataset("exid", ...)`)

* **Input:** the exiD root folder (version 2.x) containing `data/` with `XX_recordingMeta.csv`,
  `XX_tracksMeta.csv`, `XX_tracks.csv`. `base_dir` defaults to the environment variable
  `TRAJLAB_EXID_DIR`.
* **Coordinates:** planar, UTM zone 32N (EPSG:25832): local `xCenter`/`yCenter` plus the recording's
  UTM origin; also `utm_x`, `utm_y`, `orientation`.
* **Time:** frames at the recording's frame rate (25 Hz) from a fixed base time.
* **Classes:** canonical (`class_provider` keeps the exiD label).
* **Lanes:** exiD gives the HD-map lanelet of each sample (`lanelet_id`) and a lane-change flag
  (`lanelet_lane_change`), not lane numbers. `evaluation.datasets.map_exid_lanes` derives lane labels
  per direction from the lateral order of the lanelets in 10 m bins: lanelets closer than 1.5 m are
  one lane; only the leftmost block of lanes without a gap above 6 m is the carriageway; the number of
  main lanes is a low quantile of the lane count per bin; a lanelet right of lane 1 within 1.5 lane
  widths is the auxiliary lane 0, farther right −1. Directions where lanes with different labels
  overlap laterally in more than 5 % of the bins, or with fewer than two main lanes, are excluded.
* **Site configuration:** `evaluation.datasets.exid_evaluation_case(recording_id, direction)` returns
  the input cropped to the carriageway (samples on ramps beyond the gore or parallel roads would pull
  the alignment), a reference line built from the carriageway samples, the lane mapping, and a config
  dict with `n_main_lanes` and the auxiliary-lane zones from the mapping.
* **Quirks:** exiD sections are short and curved; the evaluation case uses a reference-line tolerance
  of 1 m. The lane mapping can produce very short auxiliary-lane zones; use
  `lanes.hmm.min_aux_zone_m = 50` with the HMM (as in the shipped presets). exiD's lane-change flag is
  not used to chain lanelets, because at merges and splits exiD links lanelets of different lanes
  without a lane change.

### RWTH A43

`read_a43(path, base_timestamp=None, time_window_s=None)`

* **Input:** one CSV per travel direction with the columns `tseconds`, `ttimestamp`, `ID`,
  `VehicleCategory`, `Length`, `Width`, `x`, `y`. `time_window_s=(t0, t1)` reads a part only.
* **Coordinates:** road-aligned. `x` runs along the road in the direction of travel, `y` across it,
  positive to the left (heavy vehicles have the smallest `y`).
* **Time:** absolute time from `ttimestamp` and `tseconds`; 10 Hz.
* **Classes:** canonical from `VehicleCategory`.
* **Lanes:** no lane information (no `lane_gt`).
* **Site configuration:** set `n_main_lanes` for the site. The camera set-up is not documented in the
  sources used here; on this dataset the heavy-vehicle offset differed between lanes within a view.

### NGSIM (I-80, US-101)

`read_ngsim(path, site=None)`

* **Input:** one 15-minute vehicle-trajectory file, either the original whitespace-separated `.txt`
  or a CSV with the NGSIM column names. `site` is `"i-80"` or `"us-101"`; if omitted it is taken from
  the path (falling back to I-80).
* **Truncated CSV exports:** CSV files with exactly 1,048,575 data rows were cut at a spreadsheet row
  limit (on one I-80 period, 1,725 of 2,052 vehicles remained). The reader then switches to the
  `.txt` file next to it if present and warns otherwise. **Prefer the `.txt` originals.**
* **Coordinates:** road-aligned, feet converted to meters. `Local_Y` is along the road; `Local_X`
  (distance from the left edge) becomes `pos_lat` with the sign flipped (positive to the left).
  Duplicate (vehicle, time) rows are dropped.
* **Time:** `Global_Time` (ms); 10 Hz.
* **Classes:** `v_Class` 1 → `Motorcycle`, 2 → `Car`, 3 → `Truck`.
* **Lanes:** `lane_gt` from `Lane_ID`, renumbered from the right. I-80: lanes 1–6 main, 7 (on-ramp)
  → 0. US-101: lanes 1–5 main, 6 (auxiliary lane) → 0, 7 and 8 (ramps) → −1. The provider lanes
  contain known errors (Coifman & Li 2017).
* **Auxiliary-lane zones:** `attrs["auxiliary_lane_zones"]` holds the extent of the provider's
  auxiliary lane (1–99 % of its samples), ready for `lanes.auxiliary_lane_zones`; on the periods
  checked, about 82–203 m (I-80 on-ramp) and 189–396 m (US-101 auxiliary lane). Without it, the I-80
  on-ramp lane became lane 1 and all lanes shifted by one in that section. The US-101 ramps (provider
  lanes 7 and 8) are not in it; the site files `ngsim_i80` and `ngsim_us101`, made for the preset `ngsim`,
  cover them.
* **Site configuration:**
  ```python
  gdf = readers.read_ngsim("path/to/NGSIM/I-80/trajectories-0400-0415.txt")
  cfg = trajlab.PipelineConfig.from_dict(
      {
          "lanes": {
              "n_main_lanes": gdf.attrs["n_lanes"],  # 6 (I-80) or 5 (US-101)
              "auxiliary_lane_zones": gdf.attrs["auxiliary_lane_zones"],
          }
      }
  )
  ```
  Dense queues with overlapping positions make the cross-vehicle conflict resolution oscillate;
  consider the damped HMM resolution or `lanes.resolve_conflicts = False`.
* **Caveat:** the provider lanes are not ground truth. Our labels and the provider lanes are derived
  from the same lateral positions, which Coifman & Li (2017) report as unreliable; their agreement
  does not show that the lanes are correct.

### NGSIM, Montanino & Punzo reconstruction

`read_ngsim_reconstructed(path, base_timestamp=...)`

* **Input:** the CSV of the Montanino & Punzo reconstruction of NGSIM I-80.
* **Output:** a plain DataFrame (no lateral position, no geometry) with `id`, `datum` (10 Hz frames
  from a fixed base time), `pos_lon` (m), `speed` (km/h), `acceleration` (m/s², the reconstruction's
  own), `length`, `class`, `lane_provider`, `id_front`.
* **Use:** for kinematic comparisons only; it is not a pipeline input.

### NGSIM, lane-level re-extraction (Coifman & Li)

`read_ngsim_relabelled(path, columns=None, time_unit="ms", length_unit_m=0.3048, lane_from_left=True, n_main_lanes=6, sep=None)`

* **Purpose:** adapter for a lane-level re-extraction of NGSIM I-80 (Coifman & Li 2024). The file
  format was not known when the adapter was written; the adapter maps user-given columns onto the
  internal format.
* **Input:** a table with one row per vehicle and time step. `columns` maps the roles `id`, `time`,
  `lon`, `lane` (required) and `lat`, `length`, `width`, `class` (optional) to the file's column
  names; the defaults are the NGSIM names. `sep=None` reads a CSV with header; use `r"\s+"` for
  whitespace-separated files.
* **Coordinates:** road-aligned like `read_ngsim`. Without a lateral column, `pos_lat` is NaN and the
  frame is marked `attrs["coordinates"] = "labels only"` (lane labels for comparison only).
* **Lanes:** with `lane_from_left=True`, lanes are renumbered from the right; numbers above
  `n_main_lanes` + 1 become −1, `n_main_lanes` + 1 becomes the auxiliary lane 0.

### INTERACTION

`read_interaction(path, base_timestamp=...)`

* **Input:** one `vehicle_tracks_*.csv` of a scenario (columns `track_id`, `timestamp_ms`,
  `agent_type`, `x`, `y`, `length`, `width`).
* **Coordinates:** planar, local meters (no CRS); 10 Hz.
* **Classes:** canonical from `agent_type`; pedestrians/bicycles are removed.
* **Lanes:** lanes exist only in the scenario's lanelet2 map; no `lane_gt`.
* **Site configuration:** take the lane count and auxiliary lanes from the map. The lateral-spread
  estimate gave 4 lanes at a merge.

### MONA

`read_mona(path, base_timestamp=..., time_window_s=None)`

* **Input:** one `trajectories.parquet` (INTERACTION-like columns). Reading parquet needs `pyarrow`,
  which is not a runtime dependency of the library.
* **Coordinates:** planar, local meters; 25 Hz. `time_window_s=(t0, t1)` reads a part only.
* **Classes:** canonical; pedestrians/bicycles removed.
* **Lanes:** no `lane_gt`.
* **Site configuration:** lane count and zones from the site map; the lateral-spread estimate gave
  8 lanes on one urban section. The camera set-up is not documented in the sources used here; with
  the original reading rule the per-view offset was read one lane off on one recording.

### DLR Highway Traffic

`read_dlrht(source, files, bbox=None)`, `dlrht_files(source)`

* **Input:** the dataset zip (read in place) or its extracted folder; `files` is one or more
  trajectory CSV names (5 minutes each) as listed by `dlrht_files(source)`, concatenated in time.
* **Set-up:** cameras on roadside poles along a corridor of several kilometers; 20 Hz.
* **Coordinates:** planar, UTM zone 32N (EPSG:32632), `utm_x`, `utm_y`. The corridor is long and
  curved: crop it with `bbox=(min_easting, min_northing, max_easting, max_northing)` and supply a
  reference line for curved parts. Duplicate (vehicle, time) rows are dropped.
* **Classes:** the class with the highest probability among the `classifications_*` columns (car,
  van, truck, motorbike → canonical; bicycle, pedestrian → `Other`). The probabilities themselves are
  not kept.
* **Dimensions:** `length` and `width` from the dataset's dimensions. The dataset's velocities and
  accelerations are not used.
* **Lanes:** no `lane_gt`.

### Automatum

`read_automatum(site_dir, time_window_s=None, base_timestamp=...)`, `automatum_lane_types(xodr)`

* **Input:** the folder of one recording with `dynamicWorld.json` and `staticWorld.xodr`.
* **Memory:** the JSON (1.5–3.6 GB) is loaded completely: about 10 s and 10–30 GB of memory.
  `time_window_s=(t0, t1)` limits the rows returned, not the memory needed to load.
* **Coordinates:** planar UTM; positions are relative to the file's `UTM-ReferencePoint` and are
  shifted to absolute UTM (zone from the reference point); 29.97 Hz.
* **Classes:** canonical from `objType`.
* **Lanes:** `lane_gt` from the provider's per-sample lane and road IDs and the lane types of the
  OpenDRIVE map: `driving` lanes are main lanes, numbered from the right of their travel direction;
  `onRamp`, `offRamp`, `entry`, `exit` lanes are 0; other types −1. `road_provider` keeps the road ID;
  `uuid` the object UUID.
* **Site configuration:** take the lane count and auxiliary-lane zones from the OpenDRIVE map; the
  lateral-spread estimate gave 2 instead of 3 lanes on one recording.

### Ubiquitous Traffic Eyes (UTE)

`read_ute(path, lanes=None, lane_gt=None, base_timestamp=...)`

* **Input:** one Frenet workbook with one sheet per lane (for example the "up" or "down" file of SQM-N-4;
  needs `openpyxl`, extra `readers`) or one `frenet.csv` (RML, XAM, YTDJ). The CSV files order their
  columns differently; they are matched by name.
* **Coordinates:** road-aligned; 30 Hz. `pos_lon` from `longitudinalDistance` (sign from the median
  displacement of the vehicles). `pos_lat`:
  * workbook: lane `k`'s lower line lies at the sum of the median widths (`distanceToUpperLaneLine +
    distanceToLowerLaneLine`) of the lanes below it, plus the vehicle's distance to its lower line;
  * CSV: `lateralDistance` is the distance to the center line of the vehicle's *own* lane and jumps by a lane
    width at every lane change. Each lane's center line is placed from those jumps (median over the changes
    between neighboring ids, steps of 2.5-5 m only); a pair nobody changes between gets the median step.
    The step comes from one pair of samples and is short by one sample's lateral move (about 0.03 m).
* **One direction per call:** a file may hold both directions of a road with separate `laneID` ranges
  (XAM-N, YTDJ); `lanes` keeps one.
* **Lanes:** `lane_gt` maps `laneID` to the internal numbers (1 = rightmost main lane, 0 = auxiliary lane,
  ids it does not name = -1); `pos_lat` is then oriented to grow with them. Without it `lane_gt` = `laneID`
  and lane 1 is assumed rightmost (VERIFY per site). Sites checked so far (lane ending along the road, lane
  changes by position): RML-7 `{4: 0, 3: 1, 2: 2, 1: 3}`; YTDJ-3, ids 6-10, `{9: 0, 8: 1, 7: 2, 6: 3}` (10 is
  the outer ramp lane); SQM-N-4 up `{2: 0, 3: 1, 4: 2, 5: 3}`, down `{4: 0, 3: 1, 2: 2, 1: 3}`. XAM-S-9 has
  lane changes between non-neighboring ids with longitudinal jumps of up to 34 m (ramp lanes with their own
  center line); its CSV offsets are not reliable.
* **Classes:** the dataset has none. Vehicles of at least 8 m length are `Truck`, all others `Car`
  (`class_provider = "length rule"`). Do not use the perspective correction with these classes.
* **Metadata:** `attrs["n_lanes"]` and `attrs["lane_widths_m"]` (median width per lane).

### I-24 MOTION

`read_i24motion(source, direction=None, x_origin_ft=None)`

* **Input:** a sample cut from the I-24 MOTION trajectory documents, as a parquet file or a DataFrame with one
  row per point: `id` (the provider's ObjectId), `t` (Unix s), `x`, `y` (ft) and the document attributes
  `direction`, `length_ft`, `width_ft`, `height_ft`, `coarse_class`, `flags`, `n_fragments`. Reading parquet needs
  `pyarrow`.
* **Direction:** `direction` is +1 (eastbound) or -1 (westbound); without it the sample must hold one direction.
* **Coordinates:** road-aligned; 25 Hz. The I-24 roadway coordinates run along the median (`x`) and across it
  (`y`). The provider's `x` is the back center of the vehicle; the reader moves it to the vehicle center, the
  reference of the other readers, and converts feet to meters. `pos_lat` uses a fixed offset, so outliers do not
  shift the frame. The provider positions are kept as `x_ft`, `y_ft` and the mile marker `mm`.
* **Time:** local time (America/Chicago) without time zone.
* **Classes:** canonical from `coarse_class` (sedan, midsize, pickup → `Car`; van → `Van`; semi, truck → `Truck`).
* **Lanes:** the provider delivers no lanes; no `lane_gt`. `attrs["n_lanes"]` is 4.
* **Day files and corridor:** `trajlab.io.readers.i24_motion_day` reads a time window of a provider day file
  (`read_i24motion_day`) and the window with a fixed origin of the corridor (`read_i24motion_window`,
  `read_i24motion_corridor`). The preparation before a run (lateral correction per camera, ramps, settling at the
  fragment ends) is in `trajlab.datasets.i24`: see [I-24 MOTION](datasets/i24_motion.md).

## Sources and citations

Obtain each dataset from its provider, respect its license, and cite the paper given here when you use it.

| Dataset | Source | Citation |
|---|---|---|
| highD | [levelxdata.com/highd-dataset](https://levelxdata.com/highd-dataset/) | Krajewski, R., Bock, J., Kloeker, L., & Eckstein, L. (2018). The highD dataset: A drone dataset of naturalistic vehicle trajectories on German highways for validation of highly automated driving systems. *21st International Conference on Intelligent Transportation Systems (ITSC)*, 2118–2125. [doi:10.1109/ITSC.2018.8569552](https://doi.org/10.1109/ITSC.2018.8569552) |
| exiD | [levelxdata.com/exid-dataset](https://levelxdata.com/exid-dataset/) | Moers, T., Vater, L., Krajewski, R., Bock, J., Zlocki, A., & Eckstein, L. (2022). The exiD dataset: A real-world trajectory dataset of highly interactive highway scenarios in Germany. *IEEE Intelligent Vehicles Symposium (IV)*, 958–964. [doi:10.1109/IV51971.2022.9827305](https://doi.org/10.1109/IV51971.2022.9827305) |
| RWTH A43 | [data.isac.rwth-aachen.de](https://data.isac.rwth-aachen.de/?p=58) | Berghaus, M., Lamberty, S., Ehlers, J., Kalló, E., & Oeser, M. (2024). Vehicle trajectory dataset from drone videos including off-ramp and congested traffic – Analysis of data quality, traffic flow, and accident risk. *Communications in Transportation Research*, 4, 100133. [doi:10.1016/j.commtr.2024.100133](https://doi.org/10.1016/j.commtr.2024.100133) |
| NGSIM | [data.transportation.gov](https://data.transportation.gov/d/8ect-6jqj) | U.S. Department of Transportation, Federal Highway Administration (2017). *Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data*. [doi:10.21949/1504477](https://doi.org/10.21949/1504477) |
| NGSIM I-80, reconstruction | [digitalmobility.unina.it/download](https://digitalmobility.unina.it/download/) | Montanino, M., & Punzo, V. (2015). Trajectory data reconstruction and simulation-based validation against macroscopic traffic patterns. *Transportation Research Part B*, 80, 82–106. [doi:10.1016/j.trb.2015.06.010](https://doi.org/10.1016/j.trb.2015.06.010) |
| NGSIM I-80, re-extraction | not publicly distributed; available from the authors | Coifman, B., & Li, L. (2024). Partial trajectory method to align and validate successive video cameras for vehicle tracking. *Transportation Research Part C*, 158, 104416. [doi:10.1016/j.trc.2023.104416](https://doi.org/10.1016/j.trc.2023.104416) |
| INTERACTION | [interaction-dataset.com](https://interaction-dataset.com/) | Zhan, W., Sun, L., Wang, D., Shi, H., et al. (2019). INTERACTION dataset: An INTERnational, adversarial and cooperative moTION dataset in interactive driving scenarios with semantic maps. arXiv:1910.03088. [doi:10.48550/arXiv.1910.03088](https://doi.org/10.48550/arXiv.1910.03088) |
| MONA | [MONA documentation](https://tum-cps.pages.gitlab.lrz.de/mona-dataset) | Gressenbuch, L., Esterle, K., Kessler, T., & Althoff, M. (2022). MONA: The Munich motion dataset of natural driving. *IEEE 25th International Conference on Intelligent Transportation Systems (ITSC)*, 2093–2100. [doi:10.1109/ITSC55140.2022.9922263](https://doi.org/10.1109/ITSC55140.2022.9922263) |
| DLR Highway Traffic (DLR Test Bed Lower Saxony) | [Zenodo](https://doi.org/10.5281/zenodo.14012005) | Schicktanz, C., Klitzke, L., Gimm, K., Lüdtke, R., Liesner, K., Mosebach, H. H., Heuer, F., Wodtke, A., & Asbach, L. (2025). The DLR Highway Traffic Dataset (DLR-HT): Longest road user trajectories from a German highway. *IEEE International Automated Vehicle Validation Conference (IAVVC)*, 1–8. [doi:10.1109/IAVVC61942.2025.11219599](https://doi.org/10.1109/IAVVC61942.2025.11219599) |
| AUTOMATUM DATA | [automatum-data.com](https://automatum-data.com/) | Spannaus, P., Zechel, P., & Lenz, K. (2021). AUTOMATUM DATA: Drone-based highway dataset for the development and validation of automated driving software for research and commercial applications. *IEEE Intelligent Vehicles Symposium (IV)*, 1372–1377. [doi:10.1109/IV48863.2021.9575442](https://doi.org/10.1109/IV48863.2021.9575442) |
| Ubiquitous Traffic Eyes | [GitHub: Ubiquitous-Traffic-Eye](https://github.com/Ruyi-Feng/Ubiquitous-Traffic-Eye) | Feng, R., Zhu, H., Sze, N. N., Wang, S., & Li, Z. (2025). Ubiquitous Traffic Eyes: Trajectory dataset focus on multiple traffic states and state transition on urban expressways. *Transportation Letters*, 18(2), 446–462. [doi:10.1080/19427867.2025.2559276](https://doi.org/10.1080/19427867.2025.2559276) |
| I-24 MOTION | [i24motion.org/data](https://i24motion.org/data) | Gloudemans, D., Wang, Y., Ji, J., Zachár, G., Barbour, W., Hall, E., Cebelak, M., Smith, L., & Work, D. B. (2023). I-24 MOTION: An instrument for freeway traffic science. *Transportation Research Part C: Emerging Technologies*, 155, 104311. [doi:10.1016/j.trc.2023.104311](https://doi.org/10.1016/j.trc.2023.104311) |

## Further references

- Coifman, B., & Li, L. (2017). A critical evaluation of the Next Generation Simulation (NGSIM) vehicle trajectory
  dataset. *Transportation Research Part B*, 105, 362–377.
  [doi:10.1016/j.trb.2017.09.018](https://doi.org/10.1016/j.trb.2017.09.018)
- Montanino, M., & Punzo, V. (2013). Making NGSIM data usable for studies on traffic flow theory: Multistep method
  for vehicle trajectory reconstruction. *Transportation Research Record*, 2390, 99–111.
  [doi:10.3141/2390-11](https://doi.org/10.3141/2390-11)
