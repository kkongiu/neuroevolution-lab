# LIFE246 — the pre-action collision flag preserves crisis prediction
18 December 2026; simulation only. Commit 378f7b453cbb3f8929830ecd4bc2eb33f451489e.
Run 50292221031/job 155124964152, Validation 50292220644.
Artifact 17226021005, SHA-256 `b178998dc47ecc46a88e0ab6b0f0bd3b6bd5f52ad2c8cf93d81872b9c400e7d0`.
Independent replay checked 144 world ledgers and 3,456 held-out probabilities.

864 windows, all complete, 588 fit-supported, 394 events. Local collision
flag found 226 of 230 instrumented positive windows, no false positives
for that binary label (F1 .99123). Brier gain .01508 [.00936,.02081] vs
reserve/trend, .00951 [.00518,.01385] vs shuffled control, and −.00032
[−.00102,.00038] vs all-tick observation. Noninferiority and all frozen
diagnostic requirements passed. No controller changes and no promotion.
The flag fidelity is not a measure of how many crises were detected.
