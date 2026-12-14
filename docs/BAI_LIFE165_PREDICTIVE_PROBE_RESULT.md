# LIFE165 — Delayed payoff prediction: result
14 December 2026, Europe/Rome. Source commit `fae5a70751981859bd1e4f7ab32e0d40cbd8d905`; [experiment](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49298308497), job 151683544925; Validation 49298307270, job 151683539929; both successful. Original Actions ZIP is archived with its three files unchanged. All three JSON outputs reproduced byte for byte from the source with the pinned LIFE161 simulator.

| Prespecified criterion | Measured result |
| --- | --- |
| Informative: lower 95% bound of Brier improvement > 0.04 | +0.126123 [0.114267, 0.137980], pass |
| Informative, delays 6–8: lower bound > 0.10 | +0.249941 [0.249941, 0.249941], pass |
| Null: entire interval inside ±0.015 | −0.000042 [−0.000158, 0.000075], pass |
| Late actual readiness >0.95 when planting, 0 when waiting | 192/192 vs 0/192, pass |

2,048 training and 2,048 held-out probes; 64 seed blocks per split, 181000–181063 and 182000–182063. Lower Brier is better: 0.046427 with action and delay vs 0.172550 with delay alone (informative, all delays). Late intervals are degenerate to displayed precision because every planted late probe succeeded and every unplanted one failed in this setup. Prediction was frozen before held-out evaluation. Reset episodes were paired; schedules were scripted. Same two regimes in train and test, analyzed separately; this is not inference of a hidden regime or demonstration of learning different maturation rules.

**Decision: 4/4, no promotion.** The isolated predictor learned an action-dependent payoff on unseen seeds of this simulator. It did not control behavior, and neither net energy nor survival improved by demonstration here. A follow-up should compare decisions at equal feedback and compute, with a meaningful cost of planting/waiting, a matched no-action predictor and a strong conventional control, on fresh seeds and held-out timings. Do not treat this result as an ecological advantage.
