# trajlab.processing.events

Step 07, the lane-change event table. It adds the attributes of the surrounding vehicles at the start, the crossing
and the end of each lane change to the event table.

- Entry function: `add_event_neighbors`.
- Module: `table.py`. Besides the entry function it holds the flag `near_road_end`, which `assign_lanes` sets for lane
  changes close to either end of the road, where the observation is incomplete.
- Docs: [page 07](../../../../docs/pipeline/07_lane_change_detection.md).
