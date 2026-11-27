# trajlab.analysis

Analyses of the output of the processing chain. Use them to check how good the lanes and tracks are, with or
without ground truth, to compare methods statistically, and to look up the surrounding vehicles of a vehicle.

- `analysis.quality`: measures of the data and lane quality.
  - `lane_metrics`, against ground truth: `evaluate_lanes` and `lane_accuracy`, how many lane labels are right.
  - `lane_metrics`, without ground truth: `label_transitions` (the lane label changes), `consistency_metrics`
    (among them the [flicker](../../../docs/glossary.md#flicker), label changes undone within 2 s),
    `method_agreement` (the agreement of two labelings), `in_lane_overtakings` (vehicles that overtake each other
    within one lane, a sign of wrong lanes) and `vehicle_km`.
  - `lateral_speed_noise`: `compute_lateral_speed_noise`, the noise of the lateral speed of a dataset.
  - `gate`: the [data-quality gate](../../../docs/glossary.md#data-quality-gate) (`evaluate_gate`), which tells
    whether the events have every vehicle they need, observed long enough.
  - `degradation` and `synthetic_battery`: `degrade` (copies of the data with a known error added) and `run_battery`
    (synthetic test cases).
- `analysis.statistics`: `cluster_bootstrap` (confidence intervals that resample whole groups, for example vehicles
  or recordings), `ccc` (concordance correlation, the agreement of two measurements) and `mcnemar_exact` (a test for
  paired yes/no results).
- `analysis.interactions`: `compute_surroundings`, the six surrounding vehicles of every vehicle (ahead and behind,
  in its own lane and in the two lanes next to it; step 10 of the chain uses it), and `neighbour_on_lane`, the
  vehicle ahead or behind on a given lane.

Docs: [Evaluation](../../../docs/pipeline/11_evaluation.md), [API](../../../docs/api/analysis.md).
