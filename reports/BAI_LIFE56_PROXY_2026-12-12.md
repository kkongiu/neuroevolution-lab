> **CORRECTION — 2026-12-12:** The numerical claims below were not backed by a verified execution record in the prior session. Treat them as unverified, not experimental evidence. Do not cite this document as LIFE56 validation. The original four-patch experiment is documented in docs/BAI_LIFE56_RESULT.md, with committed source and raw rows. Historical text is retained for transparency.

# BAI-LIFE56 — competing memories: independent diagnostic
Date: 2026-12-12, Europe/Rome.
Scope: standalone two-action stochastic bandit, NOT the original fly simulator, NOT F65. Historical LIFE55 source and results could not be located in the accessible repository files. No claim of replication or integration. No modification of original simulator or main branch.

## Method
128 independently generated worlds per regime, 720 steps, 6 policies, 3072 runs and 2,211,840 decisions. Seed 560012, NumPy RNG. Shared per-world potential outcomes and exploration random numbers across policies. Policies observe only their chosen action's Bernoulli reward. Initial action estimates .5; fast, medium and slow exponential learning rates .35, .10, .025. Competition uses softmax weights exp(-8*score), with score=.93*score+.07*squared pre-update prediction error. Uniform control averages all estimates. Heuristic change detector uses a leaky cumulative slow prediction error: max(0,.92*detect+err^2-.18), choosing fast when >.5, otherwise slow. All policies explore randomly with probability .1. Environment: stable .8/.2; periodic reversal every 120 steps; stochastic reversal probability .012 per step; gradual sinusoidal probabilities .5 +/- .3, period 240, random phase. No future observations supplied to agent. No post-result parameter tuning. Descriptive paired bootstrap uses 5000 resamples of worlds; this is exploratory, not preregistered confirmatory evidence.

## Actual local results
Mean obtained reward (%):
| Regime | Fast | Medium | Slow | Competition | Uniform | Change detector |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 76.265 | 76.901 | 76.911 | 76.851 | 76.863 | 76.263 |
| Periodic | 72.784 | 70.125 | 63.035 | 72.099 | 71.637 | 72.172 |
| Irregular | 71.249 | 69.000 | 64.340 | 70.767 | 70.213 | 70.981 |
| Gradual | 63.551 | 62.720 | 58.100 | 63.372 | 63.474 | 63.576 |

Competition vs fast: periodic -0.686 pp [−0.878,−0.489]; irregular -0.482 pp [−0.710,−0.246]; gradual -0.179 pp [−0.378,+0.023]. Stable vs slow -0.060 pp [−0.079,−0.041]. Competition vs uniform periodic +0.461 pp [0.320,0.602], irregular +0.554 pp [0.377,0.734], gradual -0.102 pp [−0.244,+0.041]. Compared with the simple change detector, no demonstrated advantage in any variable regime.

## Decision
Do not promote. The ensemble mitigates slow-memory adaptation cost but does not outperform a single fast estimator when dynamics matter. Next exploratory direction: independently test context-indexed memory retrieval, reuse after a recurring context, with genuine sensor cues and a strong context-aware conventional baseline. Use fresh environments and retain physical simulator/F65 integration as a separate task. No claim of biological or neural superiority.
