# ES009 — immediate event memory search results
2026-12-12 CET. Protocol 2f4c9b9, code 4bcc3b8, summary 71613b8. All six independent optimizer replicates completed; 1440 genomes, 5760 training and 2304 validation ecological trials, 16,111,012 decisions. Twelve preliminary fixtures confirmed exact fixed LIFE128 equivalence on four short paired worlds and valid extreme parameter configurations. No merge or retuning.

| Arm | Pooled fitness | Pooled survival | Hidden survival | Combined survival |
|---|---:|---:|---:|---:|
| ES | .735330 | .860677 | .778646 | .942708 |
| Random | .732485 | .858073 | .760417 | .955729 |
| ES memory off | .636146 | .747396 | .515625 | .979167 |
| Random memory off | .668949 | .792969 | .601563 | .984375 |
| Fixed LIFE128 | .642451 | .750000 | .515625 | .984375 |
| Failure2 | .821111 | .992188 | 1 | .984375 |

Primary ES vs random +.002845 (paired optimizer-replicate t95 CI [-.044697,.050387]), two wins in six; superiority not established. Secondary ES vs fixed +.092879 [.063707,.122052], ES vs memory off +.099184 [.055184,.143183], random vs fixed +.090034 [.063425,.116644], random vs memory off +.063536 [.026406,.100666]; all four contrasts positive in six of six optimizer reps. ES vs failure2 -.085781 [-.114953,-.056608], zero wins. Secondary contrasts unadjusted; uncertainty conditional on common validation worlds. Hidden gains drive pooled improvements; combined sensor condition does not improve over fixed LIFE128. All six ES selections used 2 or 3 events, prior 1..2.318 and exploration .1244..2265; associations are descriptive, not isolated causal effects. Both search methods can tune useful memory but no reliable ES advantage. Exploration is also optimized; memory-off comparison holds selected exploration fixed but changes history availability throughout life. Reduced search budget 6x20 per method; cannot extrapolate to larger budgets. All raw replicate data and summary archived. LIFE130 should evaluate a context-sensitive memory-use mechanism and integrate the LIFE129 learned association in ecology only with causal ablations; retain failure2 and matched capacity controls. No promotion or merge.
