# LIFE242 — recent contact improves simulated reserve-risk forecasting
Recorded 2026-12-18; simulation only, no policy or simulator changes.

Frozen commit 1de7c9ef242d9d6f440ea6ea3d1ae12f0fa6e007, run 50254032619,
job 154996050477; branch validation 50254032347. Artifact 17207212601,
SHA-256 `1d1b1e3610eda72db59154752cf9d14b653aab9e121388c482c3cf53b0a9245a`.
The original is retained separately; worlds, summary and replay audit are under
reports/life242. Replay the audit against the extracted original artifact.

192 120-second episodes, 576 windows in each split, 269 held-out events,
236 held-out windows with contact, 342 with sufficient calibration support.
On 12 independent held-out seeds, Brier gain vs reserve/trend baseline:
0.01498 (95% paired t interval 0.01004 to 0.01992); vs within-cell shuffled
contact: 0.01095 (0.00795 to 0.01396). Both pass the frozen diagnostic gate.
The replay audited matched founder/food ledgers, energy closure and reconstructed
1,728 held-out probabilities and both intervals. It did not independently
replay every simulator tick from the artifact.

This is conditional prediction of death or loss of at least ten reserve units
within 30 s, not evidence that avoiding contact would help. The contact flag
comes from simulator instrumentation and is not an implemented policy sensor.
Layout and dose transfer, calibration and closed-loop benefit require separate
work. No promotion and no change to default behavior.
