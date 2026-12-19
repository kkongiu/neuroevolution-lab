# BAI LIFE261 result — per-founder energy audit

Run completed on 2026-12-19 from commit `81313a767c33dffe6620f9b26e792e62c51861bb`.

## Outcome

The preregistered diagnosis is **conversion or satiation**, not movement expenditure.
The coarse terminal bearing produces more meals and fewer unreached-food ticks, but the
extra encounters do not establish a positive usable-energy gain.

| Coarse minus local, common-time windows | Mean | 95% CI |
| --- | ---: | ---: |
| Meals | +4.208 | [+2.960, +5.457] |
| Food-energy gain | +4.587 | [-4.614, +13.788] |
| Movement debit | -0.355 | [-2.562, +1.851] |
| Net energy | +4.943 | [-5.895, +15.780] |
| Unreached-food rate | -0.001113 | [-0.001415, -0.000811] |
| Reachable-miss rate | -0.000393 | [-0.001258, +0.000472] |
| Contested-miss rate | 0 | [0, 0] |

Endpoint deaths were 11/48 for local and 6/48 for coarse. The paired endpoint table was:
35 alive in both arms, 4 dead in both, 7 saved only by coarse and 2 lost only by coarse.
This survival imbalance is encouraging but was not a preregistered promotion gate and is
not conclusive with only nine discordant pairs.

## Interpretation

Coarse records about 4.2 additional meals per founder over matched common-time exposure.
However, their mean additional credited energy is only 4.6 units and its interval crosses
zero. The mean movement debit is effectively unchanged and its interval also crosses zero.
The bottleneck is therefore no longer reaching the packet or paying for the final approach;
it is converting extra meal events into usable reserve while the energy cap and satiety
rules are active.

Across all founders, the common exposure totals 492 founder-minutes. Thirty-five of 48
founders contribute the full 720 seconds; the shortest paired exposure is 120 seconds.
Only complete 60-second windows lived by the same founder in both arms were compared.

## Decision

No controller promotion. A next experiment should audit partial meal value directly:
energy immediately before feeding, nominal packet energy, credited gain, cap loss and
subsequent satiety suppression. It should retain the same local/coarse paths and avoid a
new movement treatment until that conversion ledger is resolved.

The GitHub Actions artifact `life261-energy-audit` has digest
`sha256:9d6ac330eade0614ffb678577b225f83611324197e59b3e1da5c17413bbb4aa0`.
