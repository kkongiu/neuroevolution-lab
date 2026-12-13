# LIFE132: independent delayed-consequence validation

Decision recorded 13 December 2026 (Europe/Rome): **do not promote LIFE132**.

The [independent validation run](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49033493269) used code `eed5892661c09a1d6d6bd447636200f41be7564f`, the frozen development choice lambda = 0.99, independent seeds 143000–143031, and six conditions. The earlier failed run stopped before the matrix. The corrected run produced 3,840 unique trial records and 16,756,647 decisions. A read-only audit found no stock discrepancy and independently reproduced all seven seed-paired confidence intervals and verdicts (maximum absolute numerical difference below 6e-17).

| Comparator | Metric | Candidate minus comparator | Paired 95% interval | Lower-bound margin | Gate passed |
|---|---|---:|---|---:|---|
| utility | fitness | 0.008500 | [-0.025139, 0.042139] | 0 | No |
| uniformPolicy | fitness | 0.011894 | [-0.013959, 0.037748] | 0 | No |
| matchedImmediate | fitness | 0.005531 | [-0.020318, 0.031381] | 0 | No |
| delayedNoTemporal | fitness | 0.125955 | [0.094321, 0.157588] | 0 | Yes |
| temporalOnly | fitness | 0.015121 | [-0.020628, 0.050870] | 0 | No |
| eventOnly | fitness | 0.017628 | [-0.020317, 0.055574] | -0.03 | Yes |
| failure2 | survival | -0.058594 | [-0.094773, -0.022414] | -0.05 | No |

Two of seven gates passed. The gain against the same delayed model with temporal memory removed supports the effect of temporal information in this task, but the result against the matched immediate control does not isolate a replicable benefit of delaying credit. The event-only comparison establishes non-inferiority within its prespecified margin, not equivalence. In the survival gate the candidate was 92.97% versus 98.83% for the two-failure reflex; the confidence interval fails the five-percentage-point non-inferiority margin. No result here demonstrates a benefit in the original continuous arena.

## Reproduction files

[`artifact-manifest.json`](../reports/life132-validation/artifact-manifest.json) records the source run, artifact IDs, byte sizes and SHA-256 digests for the seven unchanged ZIP archives, including per-world results. The unmodified aggregate JSON is [`summary.json`](../reports/life132-validation/summary.json).

## Next hypothesis (not a completed or preregistered trial)

Separate the duration for which a record is retained from the delay with which an outcome arrives. Compare adaptive retention against matched fixed retention, uniform policy, an immediate-credit control, and the two-failure reflex, using identical sensory access and memory budgets. Hide the true delay from all agents. Measure survival and energy alongside the paired fitness contrast; keep the positive and negative controls and decide margins before any independent run. Use disjoint development and evaluation seeds. Do not select horizons or rewrite the LIFE132 thresholds based on this validation set.
