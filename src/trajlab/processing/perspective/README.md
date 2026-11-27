# trajlab.processing.perspective

Step 02, perspective correction. A camera that does not look straight down sees tall vehicles, such as heavy goods
vehicles, displaced to the side. This step estimates that lateral offset and removes it. The estimate comes from
preliminary lane assignments of the uncorrected data, which give the offset of the heavy vehicles from the cars in
the same lane.

- Entry function: `correct_perspective` (parameters `PerspectiveParams`).
- Modules in run order: `hgv_offsets.py` (entry function, choice of the method) -> `view_offsets.py` with `views.py`
  (one offset per camera view), `model.py` and `correction.py` (offsets per vehicle class, geometric model),
  `joint_offset.py` (joint estimate).
- Docs: [page 02](../../../../docs/pipeline/02_perspective_correction.md).
