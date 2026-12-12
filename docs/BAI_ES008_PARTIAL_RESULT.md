# ES008 — partial-observability optimizer results
2026-12-12 CET. Protocol d1249821b8401bade41667d995035a9debb0e5d5, implementation 8f0d82708088a455dc65552c0cb4475b920f4ad7. Six optimizer replicates, ten generations per replicate, 3600 genomes total, 14400 training and 2304 validation simulations, 21,278,351 ecological decisions. Shared 50% missing (coded true) and 20% flip conditional on availability. No retuning or merge.

| Arm | Fitness | Survival |
|---|---:|---:|
| Failure2 | .72189694 | .84375 |
| Stock reflex | .72019173 | .8515625 |
| Random search | .69531713 | .80208333 |
| ES frozen | .67211487 | .77734375 |
| ES | .66670919 | .76692708 |
| Random frozen | .65557836 | .74479167 |

Primary ES minus random fitness differences across six independent optimizer replicates: .02728919, -.00976631, -.03976178, .00408018, -.05024359, -.10324531. Mean -.02860794, 95% paired t CI [-.07718840,.01997253], two ES wins. Primary superiority gate failed. ES vs frozen mean -.00540567, CI [-.07118251,.06037117]. Secondary ES vs failure2 -.05518775, CI [-.10859306,-.00178244], and ES vs stock reflex -.05348254, CI [-.10688785,-.00007723]; these are unadjusted secondary contrasts, not multiplicity-controlled conclusions. Reflex controls reuse the identical held-out seeds across optimizer replicates, and intervals characterize optimizer replicate variability conditional on these seeds, not independent ecological sampling. All runs execute substrate stock/energy/capacity assertions; combine audits candidate counts and selected best genomes. Budget remains limited to ten generations. No inference that ES is universally inferior or that memory learning has been demonstrated. ES009 should evaluate mechanisms of event memory, following LIFE128, with matched capacity and search budget.

Raw replicates reports/es008_rep0_2026-12-12.json through rep5; summary reports/es008_summary_2026-12-12.json (45887fab646b1773bde55aca7ac1260061e0920f).
