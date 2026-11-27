# trajlab.experimental.i24_stitching

This package joins the pieces of one vehicle that neighboring cameras of I-24 MOTION cut apart, so that a vehicle is
one track instead of many short fragments.

**Experimental: the API may change, and the results are not validated like the rest of trajlab.**

It uses the cascade of `trajlab.processing.stitching` with the shipped parameter set
(`data/i24_stitching_n2v3_k.json`, called N2v3_K on the status page). Where two cameras see a vehicle at the same
time, it removes the offset between them and joins the pieces; across gaps of up to 5 s it joins a pair only if
speed and position fit, with limits per traffic state, and in free flow it predicts the position from the neighboring
vehicles. A different vehicle class between two cameras counts as a cost, not as a reason to reject. Links that end
below 5 m/s are flagged (`low_speed_link`), because stitching in standing queues is not validated.

`trajlab.datasets.i24.run_i24motion` runs it before the pipeline, either with
`options=I24MotionOptions(stitching="experimental")` or when the preset says `dataset: {stitching: experimental}`.

The state of the experiment (method, how it is evaluated, measures per variant, what did not help, the upper bound and
the open problems) is on the page [I-24 stitching (experimental)](../../../../docs/experimental/i24_stitching.md); the
data and their preparation on [I-24 MOTION](../../../../docs/datasets/i24_motion.md).
