# LIFE133: independent retention confirmation and passive diagnostic

13 December 2026 (Europe/Rome). **Do not promote LIFE133.** [Preregistered protocol](BAI_LIFE133_RETENTION_PROTOCOL.md). [GitHub Actions confirmation](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49054716144) on `104477e410996a8ca5db694dbb7ba7fba7420f62` passed mechanically; only one of seven scientific gates passed.

The original ZIP matched the published SHA-256. It contains four world-level JSON files (1,792 unique trial records, 7,486,758 decisions). We verified the stock ledger and re-generated the aggregate byte-identically. A separate seed-paired calculation reproduced all confidence bounds and decisions to within 7e-18.

| Cue | Comparator | Metric | Adaptive minus comparator | Paired 95% CI | Margin | Gate |
|---|---|---|---:|---|---:|---|
| Informative | fixedFast | fitness | 0.0095957 | [-0.0113859, 0.0305774] | 0 | No |
| Informative | fixedSlow | fitness | -0.0079475 | [-0.0301386, 0.0142436] | 0 | No |
| Informative | uniformRetention | fitness | -0.0000397 | [-0.0001297, 0.0000502] | 0 | No |
| Informative | matchedImmediate | fitness | 0.0094095 | [-0.0183424, 0.0371613] | 0 | No |
| Placebo | eventOnly | fitness | -0.0150104 | [-0.0405857, 0.0105650] | -0.03 | No |
| Informative | failure2 | survival | -0.1640625 | [-0.1973133, -0.1308117] | -0.05 | No |
| Informative | failure2 | net | -0.0019087 | [-0.0025953, -0.0012220] | -0.005 | Yes |

Adaptive and uniform had identical recorded values on 237 of the 256 paired worlds (114/128 when the cue was informative); this is not a formal equivalence test or a comparison of full trajectories. Survival in the informative cells was 82.42% adaptive vs 98.83% with the two-failure reflex; the survival difference was −16.41 percentage points. Net energy met its non-inferiority margin but the point estimate was lower than the reflex.

## Why the adaptive arm resembled the uniform mixture

[Passive diagnostic](../neuroevolution/bai_life133_retention_probe.js) on four fresh diagnostic seeds (147000–147003), not the confirmation seeds. In all 224 paired trial records, inserting the observer changed none of the recorded values. Across 130,306 adaptive updates in four conditions, the fast bank's mixture coefficient was always 0.4956–0.5083 (rounded); all weights were within one percentage point of 0.5. The selector was active but barely reweighted these two banks. This diagnoses the size of the observed adjustment, not its unique cause and not a universal bound.

Before re-running long ecological trials, test whether the signal offered to the selector can distinguish candidate horizons with a short, controlled positive control and an independent null. Require appreciable weight movement *and* a held-out decision benefit rather than merely multiplying the softmax temperature. Then test within-world changing delays without revealing them; preserve the matched baselines and the survival/energy gates. Nothing here tests the original continuous arena.

[Original archive manifest](../reports/life133-confirmation/artifact-manifest.json) · [Unmodified confirmation aggregate](../reports/life133-confirmation/summary.json) · [Passive diagnostic metrics](../reports/life133-confirmation/probe.json).
