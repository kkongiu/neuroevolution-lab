# LIFE236 — Recent cell re-entry is uncommon under this definition

Run [50206832959](https://github.com/kkongiu/neuroevolution-lab/actions/runs/50206832959), job 154841271545, completed on 18 December 2026 on `835f27a55c22084ed9c487de6ec3967b35203b82`. Original ZIP 17187821792, SHA-256 `c84725662d33ec59d38ff1e63fadc05fb349787b45093c92e86d9e69fb78431d`. Original trajectories are preserved separately in the user's Library. The compact archive retains each world, both founder ledgers and integer window counts; `audit236.py` reproduces the aggregates when run alongside the original extracted JSON files.

Recomputed 384 founder/grid measurements from 192 traces in 96 worlds, checked all 48 shared initializations and pulse schedules, reconstructed both-founder outcomes from ledgers, and reproduced all eight seed-cluster intervals. Meal-free is based on the recorded within-window counters, not a reconstruction of every bite time; contact counts were verified through paired/aggregate agreement only.

| Metric across 48 worlds per arm | Native | Frozen local |
|---|---:|---:|
| Total sampled displacement, grid 1 | 1308.661 | 1430.445 |
| Recent re-entry displacement | 14.498 (1.11%) | 9.345 (0.65%) |
| Sampled displacement in meal-free windows | 840.995 | 637.410 |
| Recent re-entry displacement in meal-free windows | 6.154 (0.73%) | 3.090 (0.48%) |
| Corresponding re-entry displacement, grid 0.5 | 5.485 | 1.991 |
| Worlds with nonzero coarse meal-free re-entry | 26 | 15 |
| Both founders alive | 38 | 42 |
| Total meals | 991 | 1218 |
| Mean pair net energy | −45.41 | −11.64 |

Local minus native meal-free re-entry distance per world: coarse −0.06382 [−0.17929,+0.05164], fine −0.07279 [−0.15241,+0.00683]. Local had better net energy on this sample (+33.77 [18.26,49.28]) but stayed negative, and the difference cannot be attributed to changed re-entry. Path chords at 1 Hz undercount fine movement; cell boundaries, 20 s carryover and absence of a meal are diagnostic conventions. These totals do not estimate avoidable cost, and global positions were not available to the controllers. Do not design a world-coordinate revisit veto on this basis. Next test asks whether the frozen command history can signal a different, more local form of limited progress, without changing behavior or using location as a feature. No promotion.
