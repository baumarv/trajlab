# Changelog

## 2.1.0 (unreleased)

### Planned

- Internal compatibility names (not part of the public API) are removed.
- The optional import of the merge names in `trajlab.analysis` (present only in the unpublished merge analysis) is
  removed.
- Readability: the modules `processing/stitching/cascade.py`, `processing/kinematics/montanino_punzo.py` and
  `processing/lanes/geometry.py` are brought below 600 lines, e.g. by moving their stages into modules of their
  own. The readability measures of the code are then taken again.
- Type checking: `mypy --strict` passes over the whole package (2.0.0 is checked with the project configuration of
  `pyproject.toml`, as in the CI).

## 2.0.0 (2026-11-27)

First public release. It accompanies the ANT 2027 paper (Baumann, Grau, Vortisch, *Procedia Computer Science*,
submitted to ANT 2027).

### I-24 MOTION

- `trajlab.datasets.i24`: I-24 MOTION from the provider's day files to lanes on the main carriageway. The day-file
  reader (`read_i24motion_day`, `read_i24motion_window`, `read_i24motion_corridor`, in
  `trajlab.io.readers.i24_motion_day`), the lateral correction per camera and lane with the tables of INCEPTION v1.0,
  2022-11-22, per traffic state (`estimate_i24motion_lateral_offsets`, `compute_i24motion_corrected_lateral`,
  `read_i24motion_reference_table`), the filters and masks (other carriageway, off-band positions, median-side cut,
  duplicates, `off_mainline`, `off_coverage`, settling at the fragment ends), the ramp-aligned frame, interchange
  excerpts and the runner `run_i24motion`. Site files `i24_eb`, `i24_wb`; preset `i24_motion` (with the key `dataset`
  for the runner's options, which `PipelineConfig.from_dict` ignores like `site` and `notes`).
- `trajlab.analysis.quality.gate`: an event-level data-quality gate for gap-acceptance, lane-change, follower and
  tactical analyses (`evaluate_gate`, `track_ends`, `spawn_vanish_rates`) for any pipeline output, with its thresholds
  and their sources in `config/analysis/gate_thresholds.yaml`.
- `trajlab.analysis.quality.lane_count.detect_unconfigured_lanes`: a check before a run that warns where the lateral
  occupancy shows more lanes than configured, naming the place (in miles where a mile column is given).
- `trajlab.analysis.quality.lane_metrics.detect_leader_changes` (with `compute_leaders`, `leader_change_counts`): the
  unexplained leader changes of the ANT 2027 paper as a public measure, with a split for fragmented data (changes at
  the end of the old leader's track, at the start of the new leader's track, and the rest). The ANT 2027 application
  calls it; its outputs are unchanged.
- Zone kind `weaving` (one auxiliary lane from an on-ramp to the next off-ramp).
- Documentation: [I-24 MOTION](docs/datasets/i24_motion.md), with what the data support and the open problems;
  [I-24 stitching (experimental)](docs/experimental/i24_stitching.md), the state of the stitching experiment.

### Known issues (I-24 MOTION; fix planned in 2.0.1)

They are kept in 2.0.0 so that the outputs equal those of the evaluated chain.

- `run_i24motion` can repeat an `(id, datum)`: positions off the main carriageway rounded onto the 0.1-s grid can meet
  a pipeline row of the same fragment.
- `compute_i24motion_edge_labels` gives a sample with lane -1 at a fragment end the lane of the interior.
- `read_i24motion_table` returns float columns whose values are whole numbers as int64 (the values are exact).

### Experimental

- `trajlab.experimental.i24_stitching`: stitching of the I-24 MOTION fragments with the parameter set N2v3_K
  (`stitch_i24motion`, `compute_i24motion_bridges`, `detect_i24motion_low_speed_links`), run before the pipeline with
  `dataset: {stitching: experimental}`. Its API may change.

### Added

- Processing chain `run_pipeline`: projection onto a reference line, perspective correction of tall vehicles,
  alignment, stitching and imputation, kinematic reconstruction, lane geometry, lane assignment (point-wise or HMM),
  lane-change detection and surrounding vehicles. The run metadata (configuration, versions, per-step counts,
  estimates) is attached to the output and read with `run_metadata`.
- Every processing step can be used on its own, without a configuration object: one entry function per step
  (`project_to_reference_line`, `correct_perspective`, `align_lateral_positions`, `stitch_fragments`,
  `reconstruct_kinematics`, `estimate_lane_geometry`, `assign_lanes`, `detect_lane_changes`, `add_event_neighbors`,
  `resample_tracks`, `compute_surroundings`, `enforce_platoon_consistency`) with keyword parameters whose defaults
  are those of the preset `drone_hgv_paper`; `run_pipeline` calls the same functions
  (`docs/single_steps.md`). A missing input column raises a `ValueError` that names the column and the step that
  adds it. Warnings of a step come from the logger of its module (e.g.
  `trajlab.processing.perspective.hgv_offsets`), the progress lines from `trajlab.processing.pipeline`.
- Perspective correction of tall vehicles per camera view (`perspective.correction =
  "class_offset_empirical_view"`) with the robust reading of the offset (`view_robust_reading`).
- HMM lane assignment with damped conflict resolution (`lanes.hmm.conflict_damping`) and a minimum length of
  auxiliary-lane zones for the HMM (`lanes.hmm.min_aux_zone_m`).
- Cut of uncorrectable Montanino & Punzo track ends (`kinematics.mp.trim_track_ends_sec`).
- Presets shipped with the package (`load_preset`, `list_presets`): `default`, `drone_hgv_paper`,
  `drone_topdown`, `roadside_camera`, and the paper preset `ant2027`;
  `site_config_from_attrs` for readers that provide the lane layout.
- Configuration schema and validation (`config_schema`, `validate_config`); `docs/configuration.md` is
  generated from it.
- Readers of ten trajectory datasets (`read_dataset`): RWTH A43, AUTOMATUM, DLR Highway Traffic, exiD, highD,
  I-24 MOTION, INTERACTION, MONA, NGSIM (including its reconstructed and re-extracted versions) and Ubiquitous
  Traffic Eyes. The datasets themselves are not distributed; `docs/readers.md` lists their sources and citations.
- Synthetic example data (`trajlab.examples`): two-direction motorway with HGVs and a camera hand-over
  (`synthetic_motorway`; with the true lanes and positions `synthetic_motorway_with_truth`).
- Analysis tools (`trajlab.analysis`): data quality, traffic measures, statistics (bootstrap, concordance
  correlation, McNemar test) and the neighbors and surroundings of a vehicle.
- Reproduction of the ANT 2027 tables, figures and text numbers (`applications/ant2027`). It needs the raw
  recordings, which are not part of this repository. They are available only on request and with the consent of
  the data owners.
- Environment variables `TRAJLAB_<NAME>` for data locations and switches (`trajlab.env`).

### Known issues

- The speed columns of the output (`speed`, `rel_speed_<position>`, `speed_start` / `speed_lc` / `speed_end`) are
  in km/h; all other quantities are in SI units. This is a documented exception (`docs/output_format.md`,
  `docs/glossary.md`); changing it would change the output format and is planned at the earliest for 3.0.
- The neighbor columns of the output name the center-to-center distance `headway_<position>` and the net
  distance `clearance_<position>` (both in m); the glossary (`docs/glossary.md`) calls them spacing and gap.
  The names stay until 3.0 at the earliest.
- The texts use American spelling; a few public names keep the British spelling of earlier code: the module
  `trajlab.analysis.interactions.neighbours` (with `neighbour_on_lane`),
  `trajlab.processing.pipeline.enrich_events_with_neighbours` and the dataset key `ngsim_relabelled` of
  `read_dataset`. Renaming them would break the API; they are renamed together with the column names above, at the
  earliest in 3.0.
- `pandas-stubs` is pinned below 3.1 in the `dev` extra. Version 3.1.0 of the stubs reports type errors in
  interval and timestamp comparisons (for example in `analysis/quality/recovery.py`) that do not occur at run time
  with pandas 3.1. The pin goes when the annotations are adapted to the new stubs.
