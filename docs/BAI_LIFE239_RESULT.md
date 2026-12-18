# LIFE239 — Applied turns did not beat planned straight motion

[Run 50229794633](https://github.com/kkongiu/neuroevolution-lab/actions/runs/50229794633), job 154916854441, green on 18 December 2026 at `4b567ea34ff3dc0e3cc12efbdf1bda2e9177fdcd`. Artifact 17197585601, SHA-256 `3b05f50ba2a5d47994d2892b584d4a91adf735ae250fa37dd07fcc25efcae49d`, retained in the user's Library. Compact archive and independent audit script in the repository. Rebuilt eight fitted estimators and 6,144 holdout errors using exported commands and target vectors, not by rerunning the toy world.

192 matched episodes; 1,536 fit and 1,536 holdout windows, none incomplete. The two command streams differ at 21,070 of 30,720 held-out samples. Applied curve mean error 0.30045 simulated units. Paired improvement versus:

| Control | Mean control error | Improvement [95% CI] |
| --- | ---: | --- |
| Planned straight | 0.28639 | −0.01406 [−0.01805, −0.01008] |
| Planned curve | 0.29455 | −0.00590 [−0.01101, −0.00080] |
| Applied straight | 0.31099 | +0.01053 [+0.00617, +0.01490] |

Adding applied signed turns helps relative to the applied forward-only control (~3.4%, below 10%), but the best model is still the planned straight control. The joint criterion is not met. No evidence that physical feedback would fail; applied command is not measured motion. LIFE240 tests a distinct instrumentation ceiling from realized body rates and evaluates drift over a longer interval. No intervention or promotion.
