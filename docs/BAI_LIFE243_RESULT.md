# LIFE243 — recent own meals do not clear the forecasting gate
2026-12-18; simulation only. Frozen commit 5acbd2ec116aa502a9447722548ade5caeb1db91.
Run 50263286521/job 155026990607, Validation 50263286332. Artifact 17211268237,
SHA-256 `51d97de0c1b36725e51cd766b9cb8dc43fa5d34651e68101e005995dabf98aae`.
Original ZIP retained separately; worlds, summary and replay audit are under
reports/life243.

256 episodes, 768 windows per split, 357 positive held-out outcomes, 293 with
a recent meal. Only 39/768 (5.1%) were supported by both fit subgroups. Gains
in Brier score: .000744 (95% paired t interval −.000226 to .001714) against
baseline; .000610 (−.000434 to .001654) against sham. Neither support,
effect size nor interval criteria passed. Replay checks 256 world ledgers,
the meal outcomes and 2,304 held-out probabilities.

No change to the frozen rule, no promotion. Limited support means this does
not establish that meal history can never help with a different estimator.
