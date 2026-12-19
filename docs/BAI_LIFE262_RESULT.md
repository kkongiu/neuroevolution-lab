# BAI LIFE262 result — meal credit and satiety ledger

Run completed on 2026-12-19 from commit `f4f15e5dd02f7d2134989310b3dadc62c9db69fa`.

## Outcome

The preregistered classifier returns **credited_but_variable**. The mechanistic ledger adds
an important qualification: the coarse terminal bearing creates a reliable usable-energy
benefit, but the energy ceiling discards most of the nominal value of its additional meals.

| Coarse minus local, common-time windows | Mean | 95% CI |
| --- | ---: | ---: |
| Meals | +3.833 | [+3.138, +4.528] |
| Credited food energy | +10.819 | [+3.062, +18.575] |
| Energy discarded at cap | +35.181 | [+29.330, +41.033] |
| Partial-credit meals | +5.479 | [+4.363, +6.595] |
| Partial-meal fraction | +9.78 pp | [+7.78, +11.78] |
| Movement debit | -0.451 | [-4.301, +3.399] |
| Net energy | +11.269 | [+1.050, +21.489] |
| Satiety suppression fraction | +1.89 pp | [-3.21, +6.99] |

The 3.833 additional meals carry 46 nominal energy units. Of those, 35.181 units (76.5%)
are discarded at the 100-unit energy ceiling, while 10.819 units (23.5%) are credited.
The movement debit is unchanged. The additional common-time net energy is positive, so
coarse has a real benefit despite poor conversion efficiency.

Absolute common-time means per founder were:

| Arm | Meals | Credited | Cap loss | Partial meals | Net |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local | 41.625 | 384.790 | 114.710 | 18.146 | -14.686 |
| Coarse | 45.458 | 395.609 | 149.891 | 23.625 | -3.417 |

Endpoint deaths were 7/48 for local and 3/48 for coarse. The paired endpoint table was
39 alive in both arms, 1 dead in both, 6 saved only by coarse and 2 lost only by coarse.
This remains secondary and is not conclusive by itself.

## Interpretation

LIFE262 rejects movement expenditure as the explanation. It also finds no reliable
additional suppression of ordinary motor drive from satiety. The dominant inefficiency is
mechanical: coarse reaches food while energy is already near the ceiling, turning many
meal events into partial credits.

The preregistered `energy_cap_loss` label required credited gain to remain inconclusive;
because credited gain is positive here, the automatic label is `credited_but_variable`.
The cap-loss effect is nevertheless large and statistically clear. This distinction is
reported without changing the preregistered rule after seeing the data.

Across all founders, common exposure totals 519 founder-minutes. Thirty-nine of 48 founders
contribute the full 720 seconds; the shortest paired exposure is 120 seconds.

## Decision

No controller promotion. The next movement study may now target autonomy: a student policy
must infer both food presence and one of eight terminal directions from local sensory cues,
with no exact food coordinate and no distance oracle. Training and holdout seeds must be
separate. Energy need should be an input, not a researcher gate, so the policy can learn
whether a near-cap meal is worth pursuing.

The GitHub Actions artifact `life262-meal-credit` has digest
`sha256:115760b4161897aad1df78ee62b9a99cdbfe81aabb1f122693835f777181a273`.
