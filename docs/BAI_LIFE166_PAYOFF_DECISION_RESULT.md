# LIFE166 — Does learned delayed payoff improve choices?
14 December 2026 CET. [Preregistered source](https://github.com/kkongiu/neuroevolution-lab/commit/10fa16da4d44c51af5bd699787984609518be2ef). [Experiment run 49330729930](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49330729930), job 151798835279, and Validation 49330729704, job 151798835516, succeeded. Original ZIP digest verified and three JSON members reproduced byte for byte from the pinned source. Independently checked unique offers, split seed ranges, 2,048 training and 2,048 distinct test trajectories and six paired confidence intervals. The five posted charges reuse each executed test pair; 5,120 offers are not 5,120 independent environments. The paired analysis uses 64 seed blocks.

## Results in the informative regime
| Policy | Mean net energy per offer | Invested offers / 2,560 |
|---|---:|---:|
| Action-conditioned forecast | 84.8742 | 525 |
| Direct empirical decision baseline | 84.6070 | 549 |
| Pooled (ignores action; equivalent to safe here) | 63.5156 | 0 |
| Safe | 63.5156 | 0 |
| Ex-post oracle (not a deployable policy) | 93.6844 | 687 |

Action-conditioned minus pooled +21.3586 [16.4055, 26.3117], passes >10; minus direct +0.2672 [−0.5918, 1.1261], passes the −5 noninferiority margin but **does not demonstrate superiority**. Oracle minus safe +30.1688 [25.9245, 34.4130], passes >10. All policies chose safe on all 2,560 null offers, and all viability/ledger checks passed. **5/5, no promotion.** The null labels are revealed as experimental conditions; both schedules actually take the safe action under null and the posted price still applies. Zero selections is a basic check, not robustness to unannounced changes. Pooled necessarily chooses safe given the displayed costs and identical crop estimates, so the direct learner is the stronger comparison.

Conclusion: action-dependent prediction improved the chosen policy over the necessary safe ablation. A simple direct learner captured essentially the same benefit within this run. Both saw the same reset-training records and scored two choices, but resource consumption was not otherwise equated. There is no continuous-ecology, safety-motor, autonomous learning, or novel maturity-rule claim. Next study should test transfer under changed cue/maturity distributions or repeated investment decisions under energy constraints, with strong direct baseline and a frozen ablation. Keep observation and exploration matched and do not tune on these 64 evaluation seeds.
