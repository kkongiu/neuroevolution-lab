# LIFE163 — planning from timestamped observations
14 December 2026. **5/6 preregistered criteria met. No promotion.** The ten-step history planner made better decisions than the no-memory planner, one-step history planner and history Q-learning in the primary panel, but did not meet the noninferiority margin against the planner that knows the clock update rules.

| Primary: long maturation, movement cost 45 | Mean net energy per scheduled tick |
|---|---:|
| History H10 | 0.26483 |
| Reactive H10 | 0.11691 |
| History H1 | 0.09303 |
| History Q | 0.13193 |
| Structural Memory H10 (LIFE162) | 0.31698 |
| Full H10 | 0.32295 |
| Exact H10 | 0.46605 |

Paired differences against Reactive H10 +0.14792 [0.13841,0.15742], History H1 +0.17181 [0.16279,0.18082], History Q +0.13290 [0.12176,0.14404]. Versus structural memory −0.05215 [−0.07036,−0.03394], lower bound below preregistered −0.05. All arms completed all horizons, so survival is uninformative for differences here. The history arm learns the transitions of a fixed last-token-plus-age representation (age capped at eight ticks); it does not learn physical clocks or a latent state. The history H10 panel ran about 529,161 recorded backups per trial vs 276,480 for structural memory; sparse vs dense counters and timing are implementation-dependent, not an equal-compute comparison. Exact H10 is privileged and does not share exploration.

Run 49278814729, job 151615933023 and Validation 49278814625 succeeded on source 6e6d52fbe2da11dc3e45afd7c10983ba9fc03f8a. Protocol a9c1c80ef350a675a73e3b62fd0ba9e61cdb5f73. Original artifact 16747951959. Full replay using pinned code matched every record and aggregate except measured wall time. Independent Python recalculation verified 256 worlds/64 fresh paired seeds, 2,048 ledgers, all 6,291,456 decisions by recorded counts, 24 paired intervals and six gates. No independent reimplementation of trajectories or relation to continuous ecology. No simulator, main, F65 or ES changes. To audit, unzip source.zip alongside verify.py, then run python3 verify.py.

Next useful diagnostic: distinguish poorer transfer from representation fragmentation and planning cost with an equal-budget state aggregation control and an independent holdout. Do not tune against these 64 seeds or claim learning from imagined transitions (none were used for training).
