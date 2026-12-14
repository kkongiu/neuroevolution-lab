# LIFE164 — Matched planning ceiling: result
14 December 2026, Europe/Rome. [Protocol and source](https://github.com/kkongiu/neuroevolution-lab/commit/60484975f36cab637377e57c5cfa52ab07da4da1); [experiment](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49293444877) and Validation 49293444753 succeeded. Official ZIP preserved with both original JSON members. Independently checked 256 paired worlds, 1,280 energy ledgers, all 16 paired contrasts and 3,932,160 total decisions. Seeds 180000–180063, two profiles × two travel costs.

## Primary long / cost 45
| Challenger or reference | Viable seeds | Net energy per scheduled tick | Average planning backups |
|---|---:|---:|---:|
| Raw history / cap 128 | 64/64 | 0.266113 | 348,903 |
| Coarse history / cap 128 | 64/64 | 0.271627 | 335,022 |
| Structural memory / cap 128 | 64/64 | 0.322326 | 97,003 |
| Raw frozen reference | 64/64 | 0.271749 | 532,365 |
| Structural frozen reference | 64/64 | 0.322326 | 276,480 |

The two viability criteria pass (≥61/64 each). The paired gain of coarse over raw was +0.005514 [−0.007351, +0.018379]: superiority not demonstrated. Coarse minus structural was −0.050699 [−0.066557, −0.034841]: the lower bound misses the −0.05 noninferiority margin. **2/4, no promotion.** The coarse variant performed about 4% fewer backups than capped raw, but read more successor edges (188,007 vs 179,593 on average). The structural arm performed 29% as many backups as capped coarse; it has a stronger, explicitly coded prior. These are operation counts, not hardware timings or equivalent memory budgets. The table of learned transitions itself was uncapped.

This was a discrete diagnostic, not continuous ecology. No claims about the original simulator or F65. LIFE165 has since shown an isolated payoff-prediction effect in controlled reset trials. Follow-up should ask whether predictions improve actual decisions under a shared information and compute budget; do not tune the age bins on this validation panel.
