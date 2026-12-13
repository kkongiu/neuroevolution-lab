# LIFE133 development: adaptive retention without oracle delay

13 December 2026. [Protocol](BAI_LIFE133_RETENTION_PROTOCOL.md). Source run [49049394054](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49049394054) at `8dcc41160331058045d11121a0d15448aac47d24`: job 150874520688 passed. The original Actions ZIP passed its published SHA-256; it contains four world-level JSON files and the aggregate. Regenerating the aggregate from the ZIP reproduced it byte for byte. All 224 trial keys are unique, across four development seeds, two profiles, four conditions and seven arms; 936,936 decisions. No ledger imbalance.

| Hidden delay | Cue | Adaptive | Fixed fast | Fixed slow | Uniform mixture | Matched immediate | Event-only | Two-failure reflex |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | Informative | 0.74377 | 0.79057 | 0.71244 | 0.74359 | 0.70179 | 0.70567 | 0.78170 |
| 8 | Placebo | 0.57074 | 0.69584 | 0.64540 | 0.57074 | 0.60149 | 0.70567 | 0.78170 |
| 32 | Informative | 0.62243 | 0.74467 | 0.61634 | 0.62243 | 0.65494 | 0.70149 | 0.82310 |
| 32 | Placebo | 0.69100 | 0.69393 | 0.65605 | 0.69092 | 0.63007 | 0.70149 | 0.82310 |

Descriptive fitness only: fixed fast exceeded adaptive in both informative conditions and adaptive is indistinguishable from the uniform mixture at delay 32 in this sample (same recorded fitness, not an equivalence test). These traces do not log the mixture weights themselves, so identical ecological outcomes cannot distinguish similar weights from policy changes too small to affect sampled actions. No tuning or selection from these four seeds. The prior fixture confirms the normalized matched-immediate update reproduces LIFE132; no change to the tested controller. The preregistered confirmation uses 32 fresh seeds and all seven gates without modification, with per-delay contrasts reported separately as descriptive. The fixed predictor lag is 8 even when the real delay is 32. No promotion and no inference about the original continuous arena.

[Original archive and hashes](../reports/life133-development/artifact-manifest.json) · [Unmodified aggregate](../reports/life133-development/summary.json).
