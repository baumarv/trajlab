# trajlab.io

Reading data into the input format of the processing chain: one reader per public trajectory dataset, synthetic test
scenarios with known ground truth and a minimal reader of OpenDRIVE files (`.xodr`, a standard file format for road
networks).

- `read_dataset` (`trajlab.io.readers`) reads a dataset by name and calls its reader, for example `read_highd`,
  `read_exid`, `read_ngsim`, `read_interaction`, `read_automatum` or `read_ute`. The day files of I-24 MOTION are read
  through `trajlab.datasets.i24` ([I-24 MOTION](../../../docs/datasets/i24_motion.md)); its readers live here in
  `readers/i24_motion_day.py`.
- `make_scenario`, `default_scenario` (`trajlab.io.synthetic`): straight-road scenarios with known lanes, for tests
  of a single step. For a first run use `trajlab.examples.synthetic_motorway` instead, a curved two-direction
  motorway with heavy goods vehicles and a camera hand-over.
- `read_opendrive`, `lane_boundaries` (`trajlab.io.opendrive`): reference lines and lane boundaries from a `.xodr`
  file.

Docs: [Dataset readers](../../../docs/readers.md), [Output format](../../../docs/output_format.md),
[API](../../../docs/api/io.md).
