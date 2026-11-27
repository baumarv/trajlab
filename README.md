# trajlab

trajlab turns raw vehicle trajectories from drone and overhead-camera recordings into clean tracks with lanes, lane
changes and surrounding vehicles. It is for researchers and traffic engineers who want to analyze driving behavior,
such as lane changing, car following or merging, on public datasets or on their own recordings.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/baumarv/trajlab/actions/workflows/ci.yml/badge.svg)](https://github.com/baumarv/trajlab/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24591028.svg)](https://doi.org/10.5281/zenodo.24591028)

<!-- author's text, do not edit -->
During my PhD at the Karlsruhe Institute of Technology (KIT), [Institute for Transport Studies (IfV)](https://www.ifv.kit.edu/), I have spent
the past years working on driver behavior modeling and microscopic traffic flow simulation. Vehicle trajectories
are a very promising data source for this work. A wide range of datasets is now [freely available](#supported-datasets), and with simple
camera drones, recording your own trajectories has become fairly easy. Unfortunately, trajectory datasets often
come in different formats and at different levels of processing. To use different datasets in a consistent way,
I implemented a number of processing algorithms over the past years and combined them into [one pipeline](docs/pipeline/00_overview.md). Some of
them are [established methods](docs/method.md), some I extended with a few engineering hacks, and some are methods of my own.
trajlab is a collection of all of this. Beyond the processing methods, it contains [readers](docs/readers.md) for several established
datasets and formats, as well as scripts for analyzing driving behavior that came out of my PhD work, starting with
lane changing; analyses of car following and merging will follow with the corresponding papers. I would like to
share them here, since they might be useful for other researchers and data nerds as well. I will try to keep the
repository reasonably up to date and add new methods from time to time. [Contributions](#contributing) from outside are always
welcome. In this spirit, happy coding everybody ;)

## Installation

You need Python 3.11 or newer. Install from source:

```bash
git clone https://github.com/baumarv/trajlab.git
cd trajlab
pip install ".[viz]"           # the package and matplotlib, enough for the quickstart and the figures
```

Other extras, all listed under `[project.optional-dependencies]` in [pyproject.toml](pyproject.toml):

```bash
pip install .                  # the package alone, without figures
pip install ".[plots]"         # paper figures (matplotlib, plotly, kaleido; kaleido needs Chrome/Chromium)
pip install ".[readers]"       # readers of spreadsheet and parquet based datasets (openpyxl, pyarrow)
pip install -e ".[dev]"        # development: tests, ruff (see CONTRIBUTING.md)
```

## Quickstart

The quickstart needs no download: a synthetic two-direction motorway ships with the package, with cars, heavy goods
vehicles and a camera hand-over (the place where one camera's view ends and the next begins). Run it from the
repository folder:

```bash
python examples/quickstart.py
```

This is what [examples/quickstart.py](examples/quickstart.py) does. It reads the data, runs the processing chain,
takes the lane-change events and draws one figure:

```python
import trajlab
from trajlab.visualization.plots.sites import lateral_density

raw = trajlab.examples.synthetic_motorway(duration_s=40.0)  # synthetic drone data with HGVs and a camera hand-over
# a real recording instead: raw = trajlab.read_dataset("highd", 1, "path/to/highD.zip", direction=2)
ref_east, ref_west = trajlab.estimate_ref_lines(raw)  # one reference line per travel direction
config = trajlab.load_preset("drone_hgv_paper", site={"lanes": {"n_main_lanes": 3}})
result = trajlab.run_pipeline_detailed(raw[raw["orientation"] > 0], ref_east, config)
out, events = result.tracks, result.events

lane_changes = events[events["event_type"] == "lane_change"]
print(f"{out['id'].nunique()} vehicles, {len(lane_changes)} lane changes")
print(lane_changes[["id", "time_cross", "lane_before", "lane_after"]].head())

fig, ax = lateral_density(out)  # where the vehicles drive: lateral position along the road
fig.savefig("quickstart.png", dpi=150, bbox_inches="tight")
```

A few things in it are worth knowing before you use your own data:

- The chain runs **one travel direction at a time**. `orientation` is +1 or −1 per travel direction, so
  `raw[raw["orientation"] > 0]` selects the eastbound vehicles, and `ref_east` is their
  [reference line](docs/glossary.md), the line along the road that positions are measured
  against. `ref_west` would serve the other direction.
- A **preset** is a ready-made configuration for a kind of recording. `drone_hgv_paper` is the processing chain of
  the paper in [Papers and reproduction](#papers-and-reproduction): drone data with heavy goods vehicles, whose
  lateral position is shifted by the camera's perspective. The **site** settings describe the road; here, three main
  lanes per direction. The synthetic data do not report their lanes, so they are given.
- `run_pipeline_detailed` returns the tracks and the lane-change events. `run_pipeline` runs the same chain and
  returns only the tracks.
- In the highD line, `direction=2` is highD's own numbering of the two directions; the reader turns it into
  `orientation`.

The figure (`quickstart.png`) shows the lateral position of the eastbound vehicles along the road. The three bands
are the lanes, and the thin traces between them are lane changes.

## Your own trajectories

For a dataset that trajlab has a reader for, use `trajlab.read_dataset` (see [Supported datasets](#supported-datasets)).
For your own recording, build the input yourself: one row per vehicle and time step, as a
[GeoDataFrame](https://geopandas.org/) (a pandas table with a point position per row). It needs these columns:

| Column | Meaning |
|---|---|
| `id` | vehicle identifier |
| `datum` | time stamp of the row |
| `geometry` | the position as a point, in meters, in a metric coordinate system such as UTM (for example EPSG:25832) |
| `class` | the vehicle class as text, for example `Car`, `Truck` or `Bus` (case-insensitive); `Truck`, `Bus`, `Heavy Vehicle`, `Trailer`, `Semitrailer`, `HGV` and `LKW` (also case-insensitive) are the tall vehicles that the perspective correction shifts |
| `orientation` | +1 or −1, one value per travel direction; which direction is +1 is up to you |

From a CSV file with the columns `id`, `datum`, `x`, `y`, `class` and `orientation`:

```python
import geopandas as gpd
import pandas as pd

import trajlab

df = pd.read_csv("my_tracks.csv", parse_dates=["datum"])  # columns id, datum, x, y, class, orientation
raw = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["x"], df["y"]), crs="EPSG:25832")

ref_pos, ref_neg = trajlab.estimate_ref_lines(raw)  # one reference line per travel direction
config = trajlab.load_preset("drone_topdown", site={"lanes": {"n_main_lanes": 3}})
tracks = trajlab.run_pipeline(raw[raw["orientation"] > 0], ref_pos, config)
print(tracks[["id", "datum", "pos_lon", "pos_lat", "lane"]].head())
```

**Choose the preset by the kind of recording.** `drone_topdown` is for a drone looking straight down, as in highD and
exiD. `roadside_camera` is for a camera at the roadside looking at an angle, as in NGSIM. `drone_hgv_paper` is for
drone data in which the perspective shifts tall vehicles sideways. `default` keeps the library defaults.
`trajlab.list_presets()` gives all their names, and [Configuration](docs/configuration.md) describes the
configuration files.

**Give the number of main lanes per direction** in the site settings, as above. Ramps and acceleration lanes are
given there as well (`lanes.auxiliary_lane_zones`); trajlab does not detect them.

**Change a single option** by passing its section as a further argument. This switches off the alignment to the road
edge:

```python
config = trajlab.load_preset("drone_topdown", site={"lanes": {"n_main_lanes": 3}}, alignment={"enabled": False})
```

The output has the position along the road (`pos_lon`) and across it (`pos_lat`), the lane (`lane`, 1 = rightmost
main lane), speed, acceleration and the surrounding vehicles; [Output format](docs/output_format.md) lists every
column. [Adapting the configuration to a dataset](docs/adapting_configuration.md) says which options to check for a
new kind of data.

## What it does

The processing chain runs the steps below, one travel direction at a time. Each page describes the inputs, outputs
and options of one step ([overview](docs/pipeline/00_overview.md)).

1. [Reference line and projection](docs/pipeline/01_reference_line_projection.md): positions become road coordinates,
   the distance along the road (`pos_lon`) and the lateral position across it (`pos_lat`).
2. [Perspective correction](docs/pipeline/02_perspective_correction.md): a camera that does not look straight down
   sees tall vehicles (heavy goods vehicles) shifted sideways; the shift is estimated per camera view and removed.
3. [Alignment](docs/pipeline/03_alignment.md): the lateral position is measured from the road edge.
4. [Stitching and imputation](docs/pipeline/04_stitching_imputation.md): tracking software often cuts one vehicle's
   track into pieces (fragments), for example at a camera hand-over; stitching joins them, and imputation fills the
   gaps.
5. [Kinematic reconstruction](docs/pipeline/05_kinematics.md): speed and acceleration from the noisy positions
   (Montanino & Punzo 2015).
6. [Lane geometry](docs/pipeline/06_lane_geometry.md): where the lanes are, estimated from where the vehicles drive.
7. [Lane-change detection](docs/pipeline/07_lane_change_detection.md) and the event table.
8. [Lane assignment with a heuristic](docs/pipeline/08_lane_assignment_heuristic.md), point by point, or
9. [lane assignment with a hidden Markov model](docs/pipeline/09_lane_assignment_hmm.md), a statistical model that
   keeps the lane consistent over time (the default). Steps 8 and 9 are alternatives; one of them runs.
10. [Output grid and surroundings](docs/pipeline/10_output_grid_surroundings.md): leaders, followers and neighbors.
11. [Evaluation](docs/pipeline/11_evaluation.md) against lane ground truth, where a dataset provides it.

Each figure shows one step at work, on synthetic data where the truth is known, or on NGSIM I-80. All of them come
from [docs/scripts/make_readme_figures.py](docs/scripts/make_readme_figures.py), which calls the
[single processing steps](docs/single_steps.md) one by one.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/readme/projection.png" width="400" alt="Positions in map coordinates (left) and the same vehicles in road coordinates (right), synthetic curved road"><br>Map coordinates become road coordinates: distance along the road and lateral position. <a href="docs/pipeline/01_reference_line_projection.md">Projection</a></td>
    <td width="50%"><img src="docs/assets/readme/perspective.png" width="400" alt="Lateral offset of heavy goods vehicles against cars in lane 1 along the road, before and after the correction, synthetic data with a known offset per camera view"><br>The lateral offset of heavy goods vehicles, different in each camera view, is estimated and removed. <a href="docs/pipeline/02_perspective_correction.md">Perspective correction</a></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/readme/stitching.png" width="400" alt="Position along the road over time for tracks cut at a camera hand-over, with the bridged joints, synthetic data"><br>Fragments cut at a camera hand-over are joined into one track. <a href="docs/pipeline/04_stitching_imputation.md">Stitching</a></td>
    <td width="50%"><img src="docs/assets/readme/kinematics.png" width="400" alt="Speed and acceleration of one NGSIM I-80 vehicle from raw positions and after the reconstruction"><br>Speed and acceleration from noisy positions (NGSIM I-80), after Montanino & Punzo (2015). <a href="docs/pipeline/05_kinematics.md">Kinematics</a></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/readme/lane_geometry.png" width="400" alt="Density of the positions of NGSIM I-80 vehicles with the lane centers estimated per 50 m bin and the configured on-ramp lane"><br>Lane centers estimated from where the vehicles drive (NGSIM I-80); auxiliary lanes come from the site configuration. <a href="docs/pipeline/06_lane_geometry.md">Lane geometry</a></td>
    <td width="50%"><img src="docs/assets/readme/lane_change.png" width="400" alt="Lateral position of a vehicle during a lane change with the detected window and the true window, synthetic data"><br>A lane change and its start and end, against the true lane change of the synthetic data. <a href="docs/pipeline/07_lane_change_detection.md">Lane-change detection</a></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/ngsim/lane_labels.png" width="400" alt="Lateral position of one NGSIM I-80 vehicle during a lane change, with the provided Lane_ID and the trajlab lane over time"><br>Lanes and lane changes of NGSIM I-80, from the raw file to a table of lane changes, compared with the provided <code>Lane_ID</code>. <a href="docs/examples/ngsim_lane_changes.md">Example: NGSIM</a></td>
    <td width="50%"></td>
  </tr>
</table>

### Current limitations

The methods work on the data they were developed on, but several of them are not yet fully developed. What still
works is said with each point; the [limitations](docs/limitations.md) page gives the details and the numbers.

- Stitching joins fragments only where the match is clear, so many fragments stay separate tracks: it avoids wrong
  joins rather than missing ones. Its parameters were tuned at the camera hand-overs of one recording campaign and
  did not transfer to a long corridor covered by many cameras.
- On I-24 MOTION the lanes of the main carriageway are reliable. Lane-change events are less so: in a visual check
  58-75 % were real. Analyses that need every vehicle of an event over its whole duration, such as gap acceptance,
  do not reach the minimum data quality. See [I-24 MOTION](docs/datasets/i24_motion.md) and the state of the
  stitching experiment in [I-24 stitching (experimental)](docs/experimental/i24_stitching.md).
- The perspective correction rests on two assumptions. Heavy vehicles and cars drive, on average, at the same lateral
  position within their lane. Where positions alone are ambiguous, most heavy vehicles keep to the right, a traffic
  rule that may not hold in other countries or traffic states. It estimates one lateral offset per camera view and
  travel direction, so it does not follow offsets that change over time or across lanes, and it leaves the
  longitudinal part of the displacement uncorrected.
- The number of main lanes and the auxiliary-lane zones (ramps, acceleration and deceleration lanes) are part of the
  site configuration; they are not detected from the data.
- At the start of a section, the road-edge alignment can bend lanes that are already straight. In dense queues, the
  step that keeps two vehicles from sharing one lane position can re-sort vehicles across several lanes. Both can be
  switched off per dataset.
- In congestion, the hidden Markov model gives more leader changes that no lane change explains than the point-wise
  assignment, although it gives fewer vehicles overtaking each other within one lane. Against lane ground truth, both
  are equally accurate.
- The kinematic reconstruction cannot correct the first and last positions of a track, so 2 s are cut at each
  track end by default.

These are good places to contribute; [CONTRIBUTING.md](CONTRIBUTING.md) describes how.

## Supported datasets

`trajlab.read_dataset(name, ...)` reads one recording into the input format of the chain. Readers are included for
the datasets below. If you use one of them, please cite the paper in the last column.

The column "Configuration" names three things, separated by semicolons: the dataset file
(`trajlab/config/datasets/`); where the lane layout comes from, either the reader or a site file in
`trajlab/config/sites/`; and the recommended preset (`trajlab/config/presets/`). For the other datasets start from
the preset `default`.

| Dataset | Reader (`read_dataset` name) | Configuration | Source | Citation |
|---|---|---|---|---|
| highD | `read_highd` (`highd`) | `highd`; lanes from the reader; `drone_topdown` | [levelxdata.com/highd-dataset](https://levelxdata.com/highd-dataset/) | Krajewski, Bock, Kloeker, Eckstein (2018), ITSC, 2118–2125, [doi:10.1109/ITSC.2018.8569552](https://doi.org/10.1109/ITSC.2018.8569552) |
| exiD | `read_exid` (`exid`) | `exid`; lanes per location from the map; `drone_topdown` | [levelxdata.com/exid-dataset](https://levelxdata.com/exid-dataset/) | Moers et al. (2022), IEEE IV, 958–964, [doi:10.1109/IV51971.2022.9827305](https://doi.org/10.1109/IV51971.2022.9827305) |
| RWTH A43 | `read_a43` (`a43`) | `a43`; site `a43` | [data.isac.rwth-aachen.de](https://data.isac.rwth-aachen.de/?p=58) | Berghaus et al. (2024), Communications in Transportation Research 4, 100133, [doi:10.1016/j.commtr.2024.100133](https://doi.org/10.1016/j.commtr.2024.100133) |
| NGSIM (I-80, US-101) | `read_ngsim` (`ngsim`) | `ngsim`; lanes from the reader; `roadside_camera`. Alternatively the sites `ngsim_i80`, `ngsim_us101` with the experimental preset `ngsim` | [data.transportation.gov](https://data.transportation.gov/d/8ect-6jqj) | U.S. DOT FHWA (2017), Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data, [doi:10.21949/1504477](https://doi.org/10.21949/1504477) |
| NGSIM I-80, reconstruction by Montanino & Punzo | `read_ngsim_reconstructed` (`ngsim_reconstructed`) | comparison only | [digitalmobility.unina.it/download](https://digitalmobility.unina.it/download/) | Montanino, Punzo (2015), Transportation Research Part B 80, 82–106, [doi:10.1016/j.trb.2015.06.010](https://doi.org/10.1016/j.trb.2015.06.010) |
| NGSIM I-80, re-extraction by Coifman & Li | `read_ngsim_relabelled` (`ngsim_relabelled`) | comparison only | see the paper | Coifman, Li (2024), Transportation Research Part C 158, 104416, [doi:10.1016/j.trc.2023.104416](https://doi.org/10.1016/j.trc.2023.104416) |
| INTERACTION | `read_interaction` (`interaction`) | `interaction`; site `interaction_zs` | [interaction-dataset.com](https://interaction-dataset.com/) | Zhan et al. (2019), arXiv:1910.03088, [doi:10.48550/arXiv.1910.03088](https://doi.org/10.48550/arXiv.1910.03088) |
| MONA | `read_mona` (`mona`) | `mona`; site `mona_merge` | [MONA documentation](https://tum-cps.pages.gitlab.lrz.de/mona-dataset) | Gressenbuch, Esterle, Kessler, Althoff (2022), ITSC, 2093–2100, [doi:10.1109/ITSC55140.2022.9922263](https://doi.org/10.1109/ITSC55140.2022.9922263) |
| DLR Highway Traffic (DLR HT), recorded at the DLR Test Bed Lower Saxony | `read_dlrht` (`dlrht`) | `dlrht`; `roadside_camera` | [Zenodo](https://doi.org/10.5281/zenodo.14012005) | Schicktanz et al. (2025), IAVVC, 1–8, [doi:10.1109/IAVVC61942.2025.11219599](https://doi.org/10.1109/IAVVC61942.2025.11219599) |
| AUTOMATUM DATA | `read_automatum` (`automatum`) | `automatum`; site `automatum` | [automatum-data.com](https://automatum-data.com/) | Spannaus, Zechel, Lenz (2021), IEEE IV, 1372–1377, [doi:10.1109/IV48863.2021.9575442](https://doi.org/10.1109/IV48863.2021.9575442) |
| Ubiquitous Traffic Eyes (UTE) | `read_ute` (`ute`) | `ute`; site `ute` | [GitHub: Ubiquitous-Traffic-Eye](https://github.com/Ruyi-Feng/Ubiquitous-Traffic-Eye) | Feng, Zhu, Sze, Wang, Li (2025), Transportation Letters 18(2), 446–462, [doi:10.1080/19427867.2025.2559276](https://doi.org/10.1080/19427867.2025.2559276) |
| I-24 MOTION | `read_i24motion` (`i24motion`); day files and preparation in `trajlab.datasets.i24` | `i24_motion`; sites `i24_eb`, `i24_wb`, `i24_wb_*` | [i24motion.org/data](https://i24motion.org/data) | Gloudemans et al. (2023), Transportation Research Part C 155, 104311, [doi:10.1016/j.trc.2023.104311](https://doi.org/10.1016/j.trc.2023.104311) |

Any other source works as described in [Your own trajectories](#your-own-trajectories). Details of each reader:
[docs/readers.md](docs/readers.md). A new reader needs a dataset file and, unless the reader reports the lane layout,
a site file ([configuration files](docs/readers.md#configuration-files)). The
[NGSIM example](docs/examples/ngsim_lane_changes.md) shows a complete run from the raw data to a table of lane
changes.

The presets are starting points, not finished settings for a dataset. Depending on the sensor and the data, adapt
the configuration: a drone looking straight down or at an angle, a camera at the roadside, positions that are
already road-aligned, the noise of the lateral position, ramps and auxiliary lanes.
[Adapting the configuration to a dataset](docs/adapting_configuration.md) gives a checklist and checks that need no
ground truth; the [NGSIM example](docs/examples/ngsim_lane_changes.md) is the worked case.

Raw data are not distributed. Every dataset has its own license, so obtain the data from its provider and point the
reader to your local copy. The repository contains only code, synthetic test data and, where the license allows it,
aggregated numbers (for example quantiles and histogram counts).

## Documentation

The documentation is online at [baumarv.github.io/trajlab](https://baumarv.github.io/trajlab/). It is written in
Markdown in [docs/](docs/index.md) and can also be built locally with MkDocs (`pip install ".[docs]"`, then
`mkdocs serve`). A good reading order after the quickstart:

1. [Example: lane changes on NGSIM](docs/examples/ngsim_lane_changes.md), a complete run on public data.
2. [Adapting the configuration to a dataset](docs/adapting_configuration.md), what to check for new data.
3. [Using single processing steps](docs/single_steps.md), one step at a time instead of the whole chain.
4. [Pipeline steps](docs/pipeline/00_overview.md), the [method](docs/method.md) and its
   [limitations](docs/limitations.md).

For looking things up:

- [Configuration](docs/configuration.md): the presets (`trajlab.list_presets()`, `trajlab.load_preset(...)`), site
  and dataset settings, and all options with their defaults.
- [Dataset readers](docs/readers.md) and [I-24 MOTION](docs/datasets/i24_motion.md).
- [Output format](docs/output_format.md): the columns of the trajectories and of the event table.
- [Glossary](docs/glossary.md): one term per thing, with units.
- [API reference](docs/api/index.md), generated from the docstrings.
- [Code style](docs/contributing/code-style.md).

Data locations and switches are read from environment variables named `TRAJLAB_<NAME>`, for example
`TRAJLAB_DATA_ROOT`, `TRAJLAB_CACHE_ROOT`, `TRAJLAB_EXID_DIR` or `TRAJLAB_HIGHD_ZIP`. The dataset files under
`trajlab/config/datasets/` name the variable of each dataset. Set one in the shell before you start Python, for
example `export TRAJLAB_HIGHD_ZIP=path/to/highD.zip` (bash) or `$env:TRAJLAB_HIGHD_ZIP = "path\to\highD.zip"`
(PowerShell). The quickstart needs none.

## Papers and reproduction

For each paper I add an application folder that regenerates its tables, figures and cited numbers from the raw
data with the package version tagged for that paper. Check out the tag, install the package and follow the folder's
`README.md` and `data_layout.md`. The expected numbers are stored in `applications/<paper>/expected/` and are
compared at the end of a run.

| Paper | Application folder | Tag |
|---|---|---|
| Baumann, Grau, Vortisch: Automated lane assignment for drone-based vehicle trajectories under perspective distortion. *Procedia Computer Science* (submitted to ANT 2027) | [applications/ant2027](applications/ant2027/README.md) | `v2.0.0` |

ANT is the International Conference on Ambient Systems, Networks and Technologies. The data of the paper, drone
recordings at two German freeway sites, are not public and not part of this repository. They are available only on
request and with the consent of the data owners, and reproducing the paper's numbers requires access to them. The
method itself runs on the synthetic example and on the public datasets above.

Two settings matter for bit-for-bit reproduction. First, clear `PYTHONPATH` (or remove the entry) if it contains a
folder that holds another checkout named `trajlab`, because Python would then import that copy instead of the
installed package. Second, a few lane labels at near-ties depend on the number of BLAS threads (the threads of the
linear-algebra library). The reproduction entry points therefore set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and
`MKL_NUM_THREADS` to 1. Keep that setting if you call the steps yourself.

## Citation

Citation metadata are in [CITATION.cff](CITATION.cff), for which GitHub shows a "Cite this repository" button. A
DOI for the software follows. Please cite the paper and the software version you used. The version is the tag (for
example `v2.0.0`) or, for any other state, the commit hash (`git describe --tags`, `git rev-parse HEAD`). Every
run also records the package version in its run metadata, `trajlab.run_metadata(out)`.

## Contributing

I welcome contributions, as issues or pull requests. [CONTRIBUTING.md](CONTRIBUTING.md) describes the
development install and the checks, and [docs/contributing/code-style.md](docs/contributing/code-style.md) the code
style. Contact: Marvin V. Baumann, KIT, Institute for Transport Studies, marvin.baumann@kit.edu.

## License

MIT, see [LICENSE](LICENSE). The license covers the code; the datasets keep their own licenses.
