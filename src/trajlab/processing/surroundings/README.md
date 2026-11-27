# trajlab.processing.surroundings

Step 10, output grid and surroundings. It puts all trajectories on a common time grid and finds, for every point, the
six surrounding vehicles: the vehicle in front and the vehicle behind, in the own lane and in each of the two adjacent
lanes.

- Entry functions: `resample_tracks` and `compute_surroundings`.
- Modules in run order: `resampling.py` (the output grid; where the Montanino & Punzo reconstruction of step 05 has
  values on the same grid, they are taken over) -> `compute_surroundings` (`trajlab.analysis.interactions.surroundings`).
- Docs: [page 10](../../../../docs/pipeline/10_output_grid_surroundings.md).
