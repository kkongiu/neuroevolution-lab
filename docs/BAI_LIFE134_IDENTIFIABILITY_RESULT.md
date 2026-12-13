# LIFE134-A result: hidden delay identifiability control

13 December 2026 (Europe/Rome). [Preregistered protocol](BAI_LIFE134_DELAY_IDENTIFIABILITY_PROTOCOL.md). [Actions run 49064992405](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49064992405), job 150925095820 passed. All six **synthetic control gates** passed. That qualifies the separate partial-feedback test only, not a promotion to ecology.

The original artifact SHA-256 matched GitHub. All 320 unique seed/condition/arm records represent 983,040 decisions. Raw metrics regenerated the aggregate byte-identically; an independent recomputation of every interval and gate agreed within 2.3e-16. The 32 world tapes had distinct digests.

| Gate | Estimate | Seed-paired 95% IC where applicable | Bound(s) | Pass |
|---|---:|---|---:|---|
| positive/adaptive-uniform | 0.12153 | [0.11844, 0.12462] | 0.1 | Yes |
| positive/adaptive-fixedShort | 0.12059 | [0.11708, 0.12409] | 0.1 | Yes |
| positive/adaptive-fixedLong | 0.12345 | [0.11913, 0.12778] | 0.1 | Yes |
| null/adaptive-uniform | -0.00028 | [-0.00217, 0.00160] | -0.025 to 0.025 | Yes |
| positive/confident-correct | 0.96554 | [0.96117, 0.96992] | 0.7 | Yes |
| positive/oracle | 0.87850 | [0.87643, 0.88057] | 0.82 | Yes |

Informative accuracy was 81.22% adaptive vs 69.07% uniform and 87.85% with the privileged oracle. The adaptive gain of 12.15 percentage points against uniform was not observed on the independent-label null. Correct confident weighting was observed on 96.55% of the eligible ticks, which exclude the first 32 ticks of each block and expert agreements. This does not imply immediate switch recognition. All accuracy comparisons include every tick.

This isolated task deliberately makes the target reconstructible from binary feedback. It does not show success with missing counterfactual outcomes or consequences affected by prior action, or say anything about survival. The next protocol [LIFE134-B](BAI_LIFE134_PARTIAL_FEEDBACK_PROTOCOL.md) uses three actions with action-specific noisy rewards observed only for the chosen action, on new seeds. It remains a bandit control.

[Original archive manifest](../reports/life134-a/artifact-manifest.json) · [Unmodified aggregate](../reports/life134-a/summary.json).
