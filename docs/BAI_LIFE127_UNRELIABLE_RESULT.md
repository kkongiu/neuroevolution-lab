# LIFE127 — unreliable stock results
2026-12-12 CET. Protocol c6912e3fc8f18d6a188034d4cb49caa71601e188, implementation 473a8b194880b92c815fa8d1dd3d04c0fbc983eb. All 32 fresh seeds, 2 profiles, 6 arms, 5 conditions completed: 1920 simulations, 8,188,565 decisions. All ecological ledgers passed. No tuning or merge.

| Sensor | Candidate survival | Frozen survival | Failure2 survival | Candidate fitness | Frozen fitness | Failure2 fitness | Decisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Visible | .9921875 | 1 | 1 | .8315675 | .8362456 | .8425935 | 1792121 |
| Noisy | .9765625 | .9921875 | .9765625 | .8147302 | .8278898 | .8195718 | 1761639 |
| Intermittent | .9765625 | 1 | 1 | .8068938 | .8226103 | .8334931 | 1787996 |
| Combined | .9453125 | .953125 | .984375 | .7840951 | .7872683 | .8194203 | 1746029 |
| Hidden | .078125 | .0546875 | .984375 | .1421235 | .1224000 | .8136685 | 1100780 |

Primary combined candidate minus frozen fitness -0.0031732 (paired 95% CI [-.0398009,.0334545]); candidate minus failure2 fitness -0.0353252 ([-.0664963,-.0041542]); survival -0.0390625 ([-.0854838,.0073588]); food -0.0453809 ([-.0545068,-.0362550]). All four primary efficacy gates failed. The candidate does not show added adaptive value; the two-failure reflex beats it in fitness in the primary regime. Diagnostic conditions are not multiplicity-adjusted confirmatory findings. Hidden performance repeats the qualitative LIFE126 collapse on independent seeds. Missing observations encoded true, not an explicit unknown flag; the stock reflex and frozen candidate produced identical aggregate metrics in all conditions. Cannot infer a general memory limitation from this alone. Prioritize LIFE128, explicit event representation and causal history ablation.

Raw condition reports: reports/life127_{visible,noisy,intermittent,combined,hidden}_2026-12-12.json. All are independent condition slices of the frozen factorial experiment, not exploratory re-tunings.
