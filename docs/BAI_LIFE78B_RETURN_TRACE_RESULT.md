# LIFE78B — Before-return diagnostic results

2026-12-12 · 13:28 Europe/Rome scheduled slot. Frozen protocol and runner: `86dacdd5cdb8dbafc7f4f444335341a3385f8ac2`. Verified 24 prior equivalences and 128/128 full trial outputs unchanged by tracing. 1,572,864 simulated decisions and 512 paired first-return snapshots. The reference reruns used for equivalence are not counted as new trials. 23 exploring returns per profile (shared across arms).

| Profile | Difference in expected reward, candidate − LIFE77 | Candidate and reference both resident | Reference only | Candidate only | Neither |
|---|---:|---:|---:|---:|---:|
| Persistent | −12.85 pp [−17.52, −8.18] | 190 | 52 | 1 | 13 |
| Reversal | −1.37 pp [−3.65, +0.92] | 99 | 26 | 17 | 114 |

In the persistent profile, 52 reference-only returns accounted for −13.13 pp of the unconditional gap (average −64.62 pp in that subset). With both resident the subset difference was +0.37 pp (descriptive). Candidate presence overall was −19.92 pp [−26.78, −13.07]. Offline decomposition: changed expert predictions −13.26 pp [−18.03, −8.49], mixture weights +0.41 pp [−0.60, +1.42]. Reversal estimate intervals include zero; subgroup results are descriptive.

This locates the persistent-profile loss at returns where the reference usually still held an entry. It does not show that making the candidate retain any entry would fix it: cache states came from different learning trajectories and presence alone does not establish useful prior information. Do not promote the persistence rule or retune mixture weights on these seeds. If a follow-on is still needed, freeze same-state hypothetical evictions under an identical cache and identical chosen feedback on new seeds; measure whether chosen victims contain demonstrably useful evidence under unchanged and reversed returns. No changes to the learner, F65, or the continuous simulator.

- Summary: `reports/BAI_LIFE78B_RETURN_TRACE_SUMMARY.json`.
- 512 paired JSON lines: `reports/BAI_LIFE78B_RETURN_TRACE_ROWS.jsonl.gz`. SHA-256 `56a2f52a957439039dd3071fb873f2c52436b29f991ef3fd6a5be359851aa6b5`.
