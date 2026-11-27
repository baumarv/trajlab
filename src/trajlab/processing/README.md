# trajlab.processing

The processing steps of the pipeline. Together they turn raw vehicle positions into trajectories along the road, with
speed and acceleration, lanes, lane changes and the surrounding vehicles. `run_pipeline` runs all of them; this
package also lets you call each step on its own ([Using single processing steps](../../../docs/single_steps.md)).

Each step has a subpackage of its own with one **entry function**. It takes a DataFrame and optional parameters,
either as keywords or as one parameter object (`KinematicsParams`, `LaneAssignmentParams`, ...). The defaults are
those of the preset `drone_hgv_paper`. The function checks its input columns and returns a new table, or a small
result object whose attributes hold the table and any extra outputs. The steps do not read the configuration:
`run_pipeline` (`pipeline.py`) calls the entry functions in order, and `_config_adapter.py` translates a
`PipelineConfig` into their parameters.

| Step | Subpackage | Entry function |
|---|---|---|
| [01 Reference line and projection](../../../docs/pipeline/01_reference_line_projection.md) | `reference_line` | `project_to_reference_line` |
| [02 Perspective correction](../../../docs/pipeline/02_perspective_correction.md) | `perspective` | `correct_perspective` |
| [03 Road-edge alignment](../../../docs/pipeline/03_alignment.md) | `alignment` | `align_lateral_positions` |
| [04 Stitching and imputation](../../../docs/pipeline/04_stitching_imputation.md) | `stitching` | `stitch_fragments`, `impute_trajectories` |
| [05 Kinematics](../../../docs/pipeline/05_kinematics.md) | `kinematics` | `reconstruct_kinematics`; optionally `enforce_platoon_consistency` after step 10 |
| [06 Lane geometry](../../../docs/pipeline/06_lane_geometry.md) | `lanes` | `estimate_lane_geometry` |
| [07 Lane-change detection](../../../docs/pipeline/07_lane_change_detection.md) | `lane_changes`, `events` | `detect_lane_changes`, `add_event_neighbors` |
| [08](../../../docs/pipeline/08_lane_assignment_heuristic.md), [09 Lane assignment](../../../docs/pipeline/09_lane_assignment_hmm.md) | `lanes` | `assign_lanes` |
| [10 Output grid and surroundings](../../../docs/pipeline/10_output_grid_surroundings.md) | `surroundings` | `resample_tracks`, `compute_surroundings` |
| [11 Evaluation tools](../../../docs/pipeline/11_evaluation.md) | outside this package, in `trajlab.analysis.quality` | `evaluate_lanes` and others |

Docs: [Pipeline overview](../../../docs/pipeline/00_overview.md), [API](../../../docs/api/processing.md).
