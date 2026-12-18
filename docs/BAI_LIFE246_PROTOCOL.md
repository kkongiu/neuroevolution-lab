# LIFE246 — local collision history and reserve risk, in shadow mode
Preregistered 18 December 2026. A prior contact signal passed LIFE242,
LIFE244 and LIFE245, but it used full wall/peer instrumentation. Test
whether a signal already available at the action decision can replace it.
No changes to actual decisions, safety protections or simulator behavior.

* 144 toy episodes, 12 fresh seeds 286100–286111, layouts 54217/54229/54251,
  doses 3/9, native/local arms, 120 s. Founder and food ledgers paired.
  Re-run without the local observer and require identical episode output.
* At each 5 Hz decision, before action, read only the existing
  `prev_collision` flag from the preceding completed movement tick.
  At t=20/50/80 reduce its past 10 seconds to a single bit, using exactly
  the 50 decision samples in that period. Never fill absent samples as
  absence of collision: incomplete windows use baseline probabilities.
* Frozen calibration from LIFE242 as in LIFE244, no refit. Combine local
  flag history with present reserve and past 10-s reserve trend. Compare
  reserve/trend alone, same model with all-tick observer contact, and a
  same-input model using the frozen shuffled calibration. Same crisis
  endpoint: death by t+30 or at least ten units lost at t+30.
* Gate: at least 432 windows from all 12 held-out seeds; 95% complete local
  windows, 25% fit-supported, F1≥.90 against observer-positive windows.
  Local Brier gain ≥.01 vs baseline and positive lower paired-t bound
  against baseline and sham, and a lower bound ≥−.005 for local minus
  observer gain. Missing windows remain part of the denominator.
* Export world ledgers and probabilities. Positive result only justifies
  considering a later controlled integration, not a brake or release.
