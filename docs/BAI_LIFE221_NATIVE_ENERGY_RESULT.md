# LIFE221 — Physiological budget audit (2026-12-17)

384 matched simulated trials, 16 fresh seeds, two layouts, 120/360 s. [Workflow](https://github.com/kkongiu/neuroevolution-lab/actions/runs/50018759076) at `cb8e42b03758891aaca69a56a6734a380fa895b7`. Initial run 50018162413 failed before simulation on a stray quote; fix only corrected syntax. Original Actions ZIP is archived byte-for-byte in order (cat original.zip.part-* > original.zip); verify SHA-256 against the [manifest](../reports/life221-native-energy/manifest.json). Extracted original [summary](../reports/life221-native-energy/summary.json) and full per-world ledgers (in the ZIP) retained. Python 3.11.18, glibc 2.43. Independent archive audit checked exact artifact hash, 384 unique keys, energy and schedule balances and all six paired net-energy intervals using seed-level averages over both layouts.

| Seconds / condition | Native mean net | Recall mean net | Paired recall − native (95% CI) |
|---|---:|---:|---:|
| 120 / steady | −42.05 | −42.05 | 0.00 [0.00, 0.00] |
| 120 / flicker | −101.35 | −67.31 | +34.03 [5.33, 62.74] |
| 120 / burst | −127.88 | −113.08 | +14.79 [−7.39, 36.98] |
| 360 / steady | −65.47 | −69.26 | −3.79 [−11.87, 4.29] |
| 360 / flicker | −133.73 | −91.58 | +42.15 [22.39, 61.91] |
| 360 / burst | −168.87 | −157.51 | +11.36 [−6.63, 29.35] |

5/6 checks: grid, energy conservation, decomposition, common schedule and contact bookkeeping passed. Intact-channel exact parity failed: no physical differences at 120 s but one of 32 paired worlds diverged at 360 s; 29 recall uses in steady at 360 s. Availability of the channel does not guarantee a current local detection; do not interpret steady as disabled recall. This is diagnostic, not a bug fix or promotion. At 360 s with flicker, survival by founder was 32.8% native vs 53.1% recall. Both mean budgets remain negative. In that condition higher total recorded baseline cost in recall is partly exposure (more surviving founder-seconds); costs conditioned on contacts are associations, not causal estimates. Do not rank movement policies by cost saved through earlier death. Food scheduled is an unattainability bound if insufficient, not a feasibility witness if sufficient.

## Next decision: LIFE222 candidate design, not run

Use identical native physics, same lawful feeding mechanics, no energy subsidy and fresh seeds. Separate three levels: (1) scheduled intake upper bound vs full-duration unavoidable native energy, (2) privileged but physically legal positive-control witness (not a candidate policy), (3) strong conventional nonprivileged local/search policies with observations and motion budgets held equal. Sweep a prespecified resource schedule and report results per founder, not just pooled stock. Validate matched layout/founders, no ledger deviations, minimum intake budgets, per-founder survival and end-minus-start energy at full horizon. A failed witness is indeterminate unless a rigorous upper bound rules the cell out; successful full-duration nonnegative balance in both founders establishes only feasibility in that cell. Freeze exact parameters, seeds, statistical criteria, and source identities before any new run. Do not change the LIFE221 checks or the native modules.
