# ES010 — sealed comparative validation results
2026-12-12 CET. Protocol 9d0d4c46fd6a685a75815d29dc3539bc179dac59, implementation 4d0c42ebb669c82af6f824d0de9d26a4d0d71de8, summary 623da9d957bd4431dda4c0d494c2234a1c0d9ec9. All six conditions, 32 new seeds, 2 profiles, 19 arms, 7296 ecological trials, 30,918,796 ecological decisions. 228 preliminary short runs (58,368 decisions), plus 12 exact failure2 row comparisons verifying equivalence of physical substrate across builders. All full ecological ledgers passed. No tuning, new optimization, promotion or merge.

| Arm | Hidden informative fitness | Hidden informative survival | Hidden informative food | Combined informative fitness | Hidden negative fitness |
|---|---:|---:|---:|---:|---:|
| Failure2 | .815412 | .988281 | .346198 | .823346 | .815412 |
| Temporal only | .742490 | .859375 | .387165 | .805111 | .589225 |
| Adaptive all | .697625 | .804688 | .352161 | .815761 | .603377 |
| ES009 ES mean | .682113 | .782552 | .329243 | .802386 | .682113 |
| ES009 random mean | .679501 | .783203 | .318160 | .813422 | .679501 |
| Event only | .669978 | .769531 | .321828 | .819409 | .669978 |
| Fixed blend | .659751 | .753906 | .332853 | .822444 | .550298 |
| Adaptive no temporal | .634466 | .734375 | .278542 | .806492 | .634466 |
| Base only | .467447 | .515625 | .186616 | .801660 | .467447 |

Primary paired seed-level hidden informative fitness contrasts (95% t intervals, 32 world seeds): temporalOnly vs mean ES009 ES +.060377 [.026187,.094568]; vs mean ES009 random +.062989 [.030863,.095116]; vs adaptive +.044865 [.007876,.081855]; vs failure2 -.072922 [-.103846,-.041998]. ES vs random +.002612 [-.012103,.017326], conditional on the fixed set of twelve previously selected champions, not an independent replication of the search algorithm. Temporal informative vs uninformative +.153265 [.110537,.195994] with identical physical law and paired seeds. Temporal-only vs base in negative condition +.121778 [.085729,.157827]: random cue partitioning changes the learning dynamics and base is not a matched temporal-information control. Direct informative/uninformative contrast is the relevant causal signal test. No-temporal arms produced exactly identical aggregate metrics across positive/negative as expected. Contrasts unadjusted for multiplicity. Temporal predictor obtains more food than failure2 descriptively but lower survival and overall fitness. Known delays, externally designed storage and distinct exploration parameters remain limitations. The six selected ES and six random champions are fixed, not independent samples of optimizer performance in this experiment.

Conclusion: temporal signal provides usable information, and simpler temporal predictor beats integrated predictive arbitration, but neither beats the programmed reflex. Prioritize a prospective LIFE131 decision-utility arbitration experiment with matched exploration, capacity, and time/energy budgets; distinguish predictor accuracy from decision quality, include null and informative cue controls and late intervention tests. No automatic promotion. Raw six reports under reports/es010_*_2026-12-12.json; complete summary archived.
