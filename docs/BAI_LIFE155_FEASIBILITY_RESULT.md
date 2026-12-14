# LIFE155 — feasibility audit, 14 December 2026

**Decision: the clustered-food stress test is feasible with foresight; no policy promoted.** Source and protocol frozen at `8694ddf787e3e0289bb568eb3fe6091dcf7c833e`. [Experiment run](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49196277899), job 151342901955, and Validation 49196277773 completed successfully.

384 discrete worlds, 64 fresh seeds (171000–171063), both refill profiles and three movement costs, each with a horizon of 3,072 ticks.

| Refill | Cost | Complete with full-tape planner | TimeRamp complete |
|---|---:|---:|---:|
| Unclustered | 15 | 64/64 | 64/64 |
| Unclustered | 30 | 64/64 | 64/64 |
| Unclustered | 45 | 64/64 | 34/64 |
| Clustered | 15 | 64/64 | 63/64 |
| Clustered | 30 | 64/64 | 5/64 |
| Clustered | 45 | 64/64 | 0/64 |

In clustered cost-45, mean TimeRamp viable lifetime was 239.8 ticks; the planner completed the entire horizon in every world. This rules out physical impossibility in the sampled panel, not lack of information as a proven cause. The planner uses perfect advance knowledge; none of these numbers establish that a real-time agent can match it. The comparison does not isolate a memory effect and does not concern the original continuous simulator or F65.

The upstream test matched the two dynamic programs to short exhaustive fixtures. The independent archival replay regenerated 128 pinned refill tapes, verified every mask hash, replayed all 384 route witnesses (1,179,648 actions), independently tallied the ledgers and reproduced the six-cell summary. This replay confirms feasibility directly; it does not independently re-solve the minimum-initial-energy recurrence. The original ZIP (including per-world data) and verification are in [reports/life155](../reports/life155).

**Next comparison:** keep the clustered tape, action set and costs fixed on fresh seeds. Compare a policy told only current stock, an otherwise matched policy with stock hidden, and the full-tape bound. A current-stock policy's failure would be a result for that policy, not proof that all causal policies fail. Do not tune against these held-out seeds or change the LIFE154 gates.
