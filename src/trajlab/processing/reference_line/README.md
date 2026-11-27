# trajlab.processing.reference_line

Step 01, reference line and projection. It converts the positions into road coordinates (Frenet coordinates):
`pos_lon`, the distance along a reference line that follows the road, and `pos_lat`, the distance across it. Points
within the first and last meter of the line are dropped.

- Entry function: `project_to_reference_line`.
- Modules in run order: `reference_line.py` (estimates the line before the step) -> `projection.py` (the projection
  and the handling of the line ends). `road_reference.py` provides road coordinates for the analyses.
- Docs: [page 01](../../../../docs/pipeline/01_reference_line_projection.md).
