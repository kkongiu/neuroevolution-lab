# LIFE174 — Transfer under feedback caused by the learner's own decisions

Preregistered 15 December 2026. Preserve LIFE173 cue, costs, rewards, donor model and four regimes (higher, lower, reversed and null). 64 fresh paired target seeds 200000–200063, 256 worlds, 65,536 offers. Development seed 200900. Target windows 0–63, 128–255 and full. A shared independent 20% draw forces investment in all four learning arms, charged in their actual net reward. Otherwise an arm invests iff predicted mean incremental reward is positive. Only that arm's investments reveal success to it. Non-investors never receive that outcome. The tape is paired; realizing the potential result for scoring does not transmit it to the policy.

The adaptive and fixed mixtures use the same three prior banks (centered, neutral, reversed), prior mass 16 per cue, initial weights .65/.20/.15 and update all banks and posterior weights with the same routine after each obtained observation within each arm. The fixed control discards the posterior weights for decisions, allowing comparison at the same state and update structure. Each arm's own choices will change the number and sequence of updates; report observation counts. Neutral and centered use the same state scaffolding and single selected predictor. Safe always waits; oracle is an unforced reference. Reward and Brier are computed on all paired simulated opportunities, including forced exploration costs and unobserved potential outcomes; this is not an observational estimator.

Eight fixed gates, paired t95 intervals with seed as unit:
1. Early oracle headroom ≥5 units and opportunities ≥25% in all informative regimes.
2. Early adaptive vs neutral pooled within seed across higher/lower: net lower bound >0.
3. Early adaptive vs centered net lower bound >−1 in each of higher/lower.
4. Early adaptive vs centered net lower bound >2 under reversal.
5. Early adaptive vs neutral net lower bound >−2 under reversal.
6. Early adaptive vs fixed same-structure net lower bound >0 under reversal.
7. Early adaptive vs neutral null net interval strictly within ±1.
8. Ledger equality between chosen investment and observations in every arm/window, identical forced-opportunity counts, bounds, and no safe investment.

No retuning or reuse of holdout seeds. No promotion: discrete static cue profiles, not within-world nonstationarity or continuous ecology. A pass would justify a prespecified intermittent-probe and within-world shift bridge; a failure requires comparing per-arm observation coverage and forced-exploration costs before changing the transfer model.
