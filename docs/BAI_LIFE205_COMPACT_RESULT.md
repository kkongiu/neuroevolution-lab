# LIFE205 — Compact memory: efficiency gain; performance gate not met

16 December 2026. Source f25947af5fa656c7d04e216f03388a3dc7eac3ad. [Execution 49792889431](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49792889431), Validation 49792889133. 2,048 ledgers, all survived, 64 fresh seeds and 512 matched environment cells.

**9/10 preregistered checks passed.** Compact used 12 vs 24 active weights after identical scouting. The retained fraction of forecast weight visits was 0.49969 [0.49841, 0.50098], not a wall-clock measurement. In the pooled non-null environments the compact-minus-full net difference was −0.00246 [−0.00536, +0.00044], crossing the preregistered noninferiority margin −0.005. This is failure to establish noninferiority, not proof of worse performance. Early recovery NI passed (+0.00927 [−0.00509, +0.02364]), null tied, and compact exceeded fixed prior (+0.03329 [0.02734, 0.03923]). No promotion; full direct model remains the comparison model for subsequent integrated tests. This was compression after scout, not a fully compact cold start.

V7 first block: LIFE201 independently replicated the provisional direct baseline; LIFE202 separated effects of feedback and planning; LIFE203 found a negative local cue × planner interaction; LIFE204 did not establish a benefit from selectively invoking that planner. LIFE205 preserves the original reference. LIFE206 starts a separate exploration feasibility bridge with hidden positions, not a transfer result.

Artifact 16996219507, SHA-256 3756421011f2ecaf400ab41edf32fd66f0418e9ae1a677c3362ef5eee945cda5. Replay summary byte-identical; only warm-up weight rounding differed (≤2.78e-17). Independent verifier recomputed 28 paired intervals and 10 gates; run python reports/life205/verify.py.
