# LIFE167 — Maturation shifts: result
14 December 2026, Europe/Rome. [Protocol and source](https://github.com/kkongiu/neuroevolution-lab/commit/99e3f1b5706794271a81412163bf9deb6b777adb), [CI 49355071342](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49355071342), job 151886536339; Validation 49355071291, job 151886536411; both succeeded. Original ZIP digest matched. Pinned source reproduced summary, per-world ledgers and all episode records byte for byte. Independently checked 256 world ledgers, all 131,072 offers, shared probes, energy accounting and 54 seed-paired contrasts. Archive retains the original per-world ledgers and summary unmodified; the full episode tape is in the pinned Actions artifact while available and reproducible from the archived source.

| Confirmatory criterion | Observed | Result |
|---|---|---|
| Adaptation, factorized vs frozen, lower bound > 2 | +5.524 [4.554, 6.495] | Pass |
| Factorized vs direct, lower bound > −5 | +1.483 [0.788, 2.178] | Pass |
| Stationary factorized vs frozen lower bound > −5 | +0.146 [−0.443, 0.735] | Pass |
| Oracle minus safe lower bound > 10 | +11.767 [10.845, 12.690] | Pass |
| Accounting, matched probe exposure and viability | All verified | Pass |

Primary window: 6,172 offers with deadlines 3–5 in the first 128 offers after the turn, on 64 independent seed blocks. Factorized 54.600, direct 53.117, frozen 49.076, safe 54.474. The superiority-to-direct contrast is secondary. **Accelerating mix**: factorized 57.897 vs safe 54.474. **Slowing mix**: factorized 51.304 vs safe 54.474, despite improving over both learners. The new learning does not demonstrate a useful advantage over staying safe in the worsening case; the mean across directions must not hide that. Values are energy units per offer, not percentages.

**5/5, no promotion.** The comparison concerns which algorithm extracts value from a shared stream of forced one-way probes, not what an agent would learn if left to choose its own observations. Next step: isolate earlier fallback to safe under downside risk, without revealing direction or giving extra feedback; verify it retains upside in the accelerating regime on fresh seed blocks. Keep a strong direct comparator and preregister a margin against the safe policy specifically in the slowing regime before any new run. Still no claim for original continuous ecology, F65, or actual organisms.
