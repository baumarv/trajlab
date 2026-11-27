# trajlab.processing.lanes

Steps 06, 08 and 09, lane geometry and lane assignment. Step 06 estimates the lane centers along the road with a
Gaussian mixture model (GMM: one cluster of lateral positions per lane, fitted in sections that move along the road)
and gives every sample a first lane. Step 08 or 09 then corrects these lanes after the lane-change detection, either
with a heuristic or with a hidden Markov model that chooses the most likely sequence of lanes per vehicle.

- Entry functions: `estimate_lane_geometry` (parameters `LaneGeometryParams`) and `assign_lanes`
  (`LaneAssignmentParams`).
- Modules in run order: `geometry_estimation.py` -> `geometry.py` (step 06); `assignment.py` -> `correction.py`
  (step 08) or `hmm.py` (step 09). `geometric.py` and `lane_sources.py` derive lane layouts outside the chain.
- Docs: [page 06](../../../../docs/pipeline/06_lane_geometry.md),
  [page 08](../../../../docs/pipeline/08_lane_assignment_heuristic.md),
  [page 09](../../../../docs/pipeline/09_lane_assignment_hmm.md).
