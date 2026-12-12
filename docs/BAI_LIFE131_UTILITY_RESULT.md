# LIFE131 — decision-utility arbitration results
2026-12-12 CET. Protocol c56d20005a6d7b1c4c9dbf936fd03e0f8774071a; implementation 42befd89e88b429404a541cd3a991783f9def533; summary 201aa40a76ac7132249a50fbde237a0ad578620a. Thirty short fixtures (7680 decisions), including 21 exact reference identities across three conditions. All six full conditions completed (3840 trials, 16,016,546 decisions), all ecological ledgers passed. No tuning or merge.

| Arm | Hidden informative fitness | Hidden informative survival | Hidden negative fitness | Combined informative fitness |
|---|---:|---:|---:|---:|
| Utility | .7632105 | .8984375 | .6390488 | .8233490 |
| Uniform policy | .7583423 | .8945313 | .6519491 | .8159496 |
| Temporal only | .7511911 | .8710938 | .5530719 | .8031812 |
| Adaptive LIFE130 | .7095866 | .8203125 | .6062169 | .8051528 |
| Utility no temporal | .6594177 | .765625 | .6594177 | .8151643 |
| Event only | .6528740 | .7460938 | .6528740 | .8194238 |
| Failure2 | .8108106 | .9804688 | .8108106 | .8306275 |

Primary hidden-positive paired fitness utility vs adaptive +.0536239 (95% CI [.0182532,.0889946]), pass; vs uniformPolicy +.0048682 [-.0238812,.0336176], fail; vs utilityNoTemporal +.1037928 [.0629054,.1446802], pass; vs temporalOnly +.0120194 [-.0212871,.0453260], fail. Survival NI vs failure2 -.0820313 [-.1210437,-.0430188], fail. Negative fitness NI vs eventOnly -.0138251 [-.0502911,.0226409], fail. Two of six gates pass; no promotion. The new action-distribution mixture improves over prediction averaging, but no causal evidence of additional benefit from adaptive utility weights over uniform mixture. The negative control fails the predeclared NI margin even though point difference is small. Energy delta is an immediate surrogate, not lifetime fitness; memory representation, lag, and arbitration are designed. No counterfactual reward provided. Further investigate causal reliability/context or longer-horizon utility, retaining uniformPolicy as essential control and failure2 as strong comparator; defer evolution of arbitration weights until evidence of functional advantage. Raw condition reports retain per-world rows and pooled metrics; paired contrasts are reproducible by combine. No merge.
