# LIFE175 — Does forgetting help after a cue reverses midstream?

15 December 2026. A preregistered bridge from LIFE174, not a promotion. Same paired cue, prices, rewards, donor history and per-arm decision-generated feedback, including 20% matched forced investments whose costs are charged. Use new target seeds 202000–202063 (dev 202900–202901), 256 worlds, 65,536 offers. Four regimes: forward to reversed, reversed to forward, stable forward, null. Forward probabilities .45/.85; reversed .85/.45; null .5/.5. The change occurs at tick 128 with no indication to any learner. Measure first 64, first 64 after change, remaining 64 and full trace.

Keep cumulative LIFE174 arms, safe and oracle. Add a matched trio of discounted adaptive, fixed, and neutral predictions. Each has three banks and same per-observation updates. Between ticks, after any observed update, each bank decays its excess success mass and total mass toward Beta(1,1) by .98, and model weights are raised to .98 and normalized (forgetting toward uniform). This applies even to ticks with no observation, never to the environment. The cumulative comparator uses the identical update path at multiplier 1; discounted fixed still computes the same bank/weight updates but bases its decisions on fixed .65/.20/.15. Discounted neutral uses its neutral bank. The variant changes the retention package, not its individual components; a positive outcome would require a separate ablation. No claim that computing three banks beats simpler ecological controllers.

Eight gates, paired t95 intervals over seeds:
1. Oracle expected gain ≥5 and positive opportunities ≥25% in each shift's early post-change window.
2. Pooled within-seed early post-change net gain vs cumulative adaptive lower bound >0.
3. Directional net non-inferiority vs cumulative adaptive, lower bound >−1 in both shifts.
4. Directional net non-inferiority vs discounted fixed, lower bound >−1 in both shifts.
5. Directional net non-inferiority vs discounted neutral, lower bound >−2 in both shifts.
6. Stable full-trace net non-inferiority vs cumulative adaptive, lower bound >−1.
7. Null full-trace net interval vs discounted neutral strictly inside ±1.
8. Ledger: observations only after own investment, same exploration opportunity count, valid bounds, safe never invests.

A pass would establish recovery only in this simulated decision task. Next bridge must add costs that carry over between choices (energy reserve/stock), then test on independent simulated trajectories with matched conventional control and safety metrics. No calibrated claim about F65 or continuous ecology.
