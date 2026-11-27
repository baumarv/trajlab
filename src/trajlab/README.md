# trajlab

The Python package of trajlab: it turns vehicle trajectories from drone and camera recordings into tracks with lanes,
lane changes and surrounding vehicles. To get started, run the [quickstart](../../examples/quickstart.py) described
in the [repository README](../../README.md#quickstart).

The top level re-exports what the quickstart and most scripts need:

- `read_dataset` reads a recording of a supported dataset;
- `estimate_ref_lines` gives one reference line per travel direction;
- `load_preset`, `PipelineConfig` and `validate_config` build and check the configuration;
- `run_pipeline` runs the processing chain and returns the tracks, and `run_pipeline_detailed` runs the same chain
  and also returns the lane-change events;
- `examples` holds synthetic example data.

The subpackages:

- [`io/`](io/README.md): readers of the public datasets, a writer, synthetic test scenarios and a reader of
  OpenDRIVE road networks.
- [`processing/`](processing/README.md): the processing steps and the chain `run_pipeline`.
- [`config/`](config/README.md): the configuration, its presets, and the site and dataset files.
- [`analysis/`](analysis/README.md): quality measures, statistics and the surrounding vehicles.
- [`visualization/`](visualization/README.md): plots and their style.
- `datasets/`: the preparation of datasets that need more than a reader, so far I-24 MOTION
  ([I-24 MOTION](../../docs/datasets/i24_motion.md)).
- [`experimental/`](experimental/i24_stitching/README.md): methods that are not yet validated, so far the stitching
  of I-24 MOTION.

The modules: `conventions` (column names, lane numbers and sign conventions), `env` (the `TRAJLAB_*` environment
variables), `examples` (synthetic example data), `metadata` (`run_metadata`, the run metadata the chain attaches to
its output) and `road_layout` (the auxiliary-lane and lane-count zones of a site).

Docs: [Home](../../docs/index.md), [API](../../docs/api/index.md).
