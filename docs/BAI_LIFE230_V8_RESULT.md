# BioMatter V8 — LIFE221–230 closeout
LIFE230 source `8ca8962ee47ff13f81a567d619a8e9b381401941`, run [50146145563](https://github.com/kkongiu/neuroevolution-lab/actions/runs/50146145563), job 154631182601 success. Artifact 17160593384, ZIP SHA-256 `5aa3118e40cab444086f709dfc80f3ccb12afb6e14db4e2a7bc276ad19b9f69b`; unmodified archive saved separately. Compact worlds, original summary and pair records accompany this report. Audit recomputed 144 endpoints, 288 founder ledgers, all 72 matched differences, 12 cells, 8 seed-cluster intervals and 5 gates against original data. No rerun or retuning.

## Frozen 12-minute holdout
12 fresh founder seeds × 3 fresh layouts × 2 food levels × 2 controllers; 72 episodes per arm. Effects are local minus native. The confidence intervals use means over six cells per founder seed, not 72 independent pairs.

| Outcome | Native | Local | Matched difference (95% interval) | Gate |
|---|---:|---:|---:|---|
| Mean net energy | −44.71 | −38.80 | +5.91 [−11.01, +22.83] | Fail |
| Both alive | 42/72 | 35/72 | −9.72 pp [−26.89, +7.45] | Fail noninferiority |
| Both alive, individually neutral and stable in final 4 min | 2/72 | 14/72 | +16.67 pp [+4.72, +28.61] | Pass |
| Intake energy | | | −39.19 [−108.45, +30.08] | Fail noninferiority |
| Peer-contact founder-step fraction | | | +12.38 pp [−1.61, +26.36] | Fail noninferiority |

Both individually neutral without the final stability requirement: 5/72 native, 24/72 local. Raw contact founder-steps difference +423.56 [−905.05, +1752.16]; rate conditions on joint exposure before first death and is not a causal safety effect. Failed noninferiority is not proof of harm. The joint endpoint improved, but survival, net energy, intake and contacts did not jointly meet prespecified requirements. One gate of five, no promotion, native unchanged. Both arm means remained energy negative, and 12 minutes is not evidence for a continuous hour.

## Across V8
- 221: recall improved net energy under short sensing interruptions, not long ones; short-interruption mean stayed negative. 222: corrected horizon audit found 48/216 joint-neutral cases at 240 s; the lowest food level was impossible under its bound. 223: steps with contact accounted for about 13–31% of expenditure by cell, not a removable cost estimate.
- 224–227: targeted braking, reserve-timed slowing, stop/search alternation and moving food timing did not establish the proposed gains versus their controls. No change adopted.
- 228 and 229: frozen local controller reduced net deficit; uncertainty remained on joint stability (228) or contact noninferiority (229). Its 229 result did not carry over across all gates in the final holdout.
- 230: some simulated pairs balance, but no strategy established transferable safety and sustainability. This is simulation-only. Preserve the final holdout and keep the native implementation unchanged. V9 begins separately at LIFE231 with new development seeds and a test of what the simulators can actually infer from reserve changes.
