# LIFE271: motion history before fixed landmarks
Simulation only; 144 new episodes (48 seeds × 3 worlds), 720 seconds each.
Use unmodified LIFE270 native odor policy and safeguards. Passively record
motion at each tick for the first 0.4 seconds after eligible clearance.
Record projected relative movement and actual post-separation gap. No
recorded information is made available to either controller.
At each frozen landmark (0.2 or 0.4 s), use only strictly prior ticks.
Exclude and count prior meal/block, short follow-up, prior physical contact,
missing geometry, and distant peer at clearance (same 1.0 bound as LIFE270).
Classify the remaining windows by first meal/block within 3 seconds;
keep neither and censored windows separate. Compare initial distance,
last gap, net closure, projected closure, closing steps and first-step
closure using cross-seed rank concordance; comparisons are descriptive,
not independent samples. Report sample and seed counts; fewer than 8
distinct seeds per outcome is inadequate coverage. No adaptation or
controller promotion regardless of outcome. Compare trace and raw result
exactly with LIFE270 on its existing non-study fixture after removing the
new field. No conclusion of causality from temporal association.
