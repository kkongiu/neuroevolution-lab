# LIFE130 — integrated memory results
2026-12-12 CET. Protocol 4c0ff3b, code e67a262, summary 63ac7c9. 56 preliminary runs passed, including identity of no-temporal arms under positive/negative cue manipulation. 2688 full ecological simulations, 11,291,492 decisions. All ecological ledgers passed. No tuning or merge.

| Arm | Hidden informative fitness | Hidden informative survival | Hidden negative fitness | Combined informative fitness |
|---|---:|---:|---:|---:|
| Adaptive all | .692934 | .792969 | .615114 | .816704 |
| Fixed blend | .690162 | .792969 | .569243 | .819989 |
| Event only | .681781 | .785156 | .681781 | .795170 |
| Temporal only | .779814 | .910156 | .551326 | .821552 |
| Base only | .485647 | .542969 | .485647 | .812964 |
| Adaptive no temporal | .632554 | .726563 | .632554 | .819916 |
| Failure2 | .813021 | .984375 | .813021 | .828307 |

Primary hidden paired fitness adaptive vs no temporal +.060380, 95% CI [.023976,.096783], pass; vs event only +.011154 [-.022394,.044701], fail; vs temporal only -.086880 [-.121386,-.052373], fail; vs fixed blend +.002772 [-.040699,.046243], fail. Survival vs failure2 -.191406 [-.232664,-.150148], fail NI. Negative adaptive vs no temporal -.017441 [-.043570,.008689], passes no substantial spurious benefit criterion, not equivalence. Two of six gates pass; overall integration not promoted. Temporal-only means base predictor with delayed cue conditioning, not exclusive use of memory without associative prior. Descriptively, temporal-only food yield .401647 vs failure2 .344666 in hidden informative ecology, despite lower survival. It degrades when cue is uninformative. Adaptive mixture fails to exploit strongest predictor, even though its addition improves against own no-temporal ablation. Prediction accuracy and action utility may differ; future work must isolate decision-level arbitration, not assume a log-loss gate is sufficient. Queue and delay externally specified; no general autonomous recall claim. New ecology deliberately modifies conditional meal probability; absolute survival not directly comparable to LIFE128/ES009. Negative physical environment identical; observed signal differs. No merge. Raw reports life130_{hidden_positive,combined_positive,hidden_negative}_{8,32}_2026-12-12.json.
