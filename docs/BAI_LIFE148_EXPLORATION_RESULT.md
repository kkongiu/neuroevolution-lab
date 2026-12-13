# LIFE148 — exploration verification

2026-12-13. Run 49122472054 and technical Validation 49122472009 succeeded. The original archive and exact summary are in reports/life148. Independent recalculation verified 2,304 unique runs, 64 seeds (163000–163063), 6,118,524 of 7,077,888 steps, stock and net-energy balances, recorded survival, and all six criteria to 1e-12.

**1/6, no promotion.** Only the stress-versus-base net-energy criterion passed. In switch/45, the fixed 5% exploration control ResidualLow survived 61/64 vs LocalFixed 64/64 and SharedResidual 43/64. Its post-hoc paired difference vs LocalFixed was −4.69 pp (95% t CI [−10.01,+0.63] pp); net energy per scheduled tick differed by −.001230 [−.004007,+.001547]. This does not establish equivalence or non-inferiority. In null/45, ResidualLow survived 3/64, LocalFixed 1/64; no arm exceeded 3/64. The fixed exploration rate is a candidate for independent validation, not a result of physiological modulation or evidence of robustness in the original continuous arena.

Next useful comparison, if not already underway: freeze the 5% and 15% controls, match information, keep energy and survival criteria preregistered, add complementary informative/null scenarios and reserve independent seeds. No result-based retuning or launch as part of this archive.
