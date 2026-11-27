# trajlab.processing.alignment

Step 03, road-edge alignment. It straightens the lanes: it shifts the lateral positions so that the right road edge
(the edge with the smallest `pos_lat`, since `pos_lat` is positive to the left) lies at a constant lateral position
along the road. Each lane then keeps one lateral position, even where the reference line does not follow the road.

- Entry function: `align_lateral_positions` (parameters `AlignmentParams`).
- Module: `road_edge.py`, with the entry function and the edge profile `align_to_lower_bound`.
- Docs: [page 03](../../../../docs/pipeline/03_alignment.md).
