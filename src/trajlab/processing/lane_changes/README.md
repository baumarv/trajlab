# trajlab.processing.lane_changes

Step 07, lane-change detection. It finds the lateral maneuvers from the smoothed lateral speed and returns them as the
event table.

- Entry function: `detect_lane_changes` (parameters `LaneChangeParams`).
- Modules in run order: `lateral_speed.py` (a median filter, then a symmetric exponential smoothing, SEWMA, after
  Thiemann, Treiber & Kesting 2008) -> `maneuvers.py` (thresholds, intervals, event attributes).
- Docs: [page 07](../../../../docs/pipeline/07_lane_change_detection.md).
