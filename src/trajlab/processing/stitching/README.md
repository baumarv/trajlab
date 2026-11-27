# trajlab.processing.stitching

Step 04, stitching and imputation. Some recordings split one vehicle into several pieces, called *fragments*, for
example where one camera hands the vehicle over to the next. Stitching joins the fragments of one vehicle into one
track; imputation fills short gaps on a regular time grid.

- Entry functions: `stitch_fragments` (its default stages are `PAPER_STAGES`, the stages of the ANT 2027 paper) and
  `impute_trajectories`.
- Modules in run order: `cascade.py` (a series of `stitch_trajectories` passes -> `bridge_joints` ->
  `impute_trajectories`). `merge_local.py` holds tools outside the chain that join the fragmented tracks of the
  vehicles around an on-ramp merge.
- Docs: [page 04](../../../../docs/pipeline/04_stitching_imputation.md).
