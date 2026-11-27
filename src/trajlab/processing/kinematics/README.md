# trajlab.processing.kinematics

Step 05, kinematics. It smooths the positions of each vehicle and derives `speed` and `acceleration` from them, with
the method of Montanino & Punzo (2015) or a Savitzky-Golay filter.

- Entry function: `reconstruct_kinematics` (parameters `KinematicsParams`).
- Optional, after the surroundings (step 10): `enforce_platoon_consistency` reconstructs each vehicle after its
  leader, so that the spacing to the leader stays positive (Montanino & Punzo 2015, Sec. 2.3.1).
- Modules in run order: `track_reconstruction.py` (entry function) -> `spatial_correction.py` (optional correction of
  the positions) -> `savgol.py`, `montanino_punzo.py` or `filters.py` (the smoothing method) -> `track_ends.py`
  (treatment of the track ends); `platoon.py` (the optional post-pass).
- Docs: [page 05](../../../../docs/pipeline/05_kinematics.md).
