# LIFE270: geometry of approach following clearance

Simulation only; 96 new episodes, 32 seeds × 3 worlds. Same native odor policy
and safeguards as LIFE269. Sample at the first movement of each eligible
clearance (energy below 40 and food within 1.5 units). Capture the relative
projection onto the separation axis, after individual movement but before
the peer collision/position rollback. No data are passed to either agent.

With a fixed ±0.002 deadband, label closing, opening or approximately steady.
Compare observed outcomes after 3 seconds. Keep incomplete windows separate.
Primary descriptive comparison is only when the other founder is within 1.0 at
clearance: compare first-event meal and first-event block, excluding immediate
same-tick peer contacts from that comparison. Report both proximity and motion
rank concordance across different seeds, pair counts and distinct seed coverage.
Pairs can reuse seeds; do not treat them as independent observations. A simulator
motion projection is not a deployable sensor. Even an apparent advantage does
not justify changing movement or bypassing the safeguards without another trial.

Smoke test repeats an existing (non-study) LIFE269 fixture with known recontact;
results and LIFE269 event records must be identical after stripping the new field.
