# LIFE145 — final validation and BioMatter V5 closure (LIFE132–145)
2026-12-13 CET. Frozen protocol e63def84fdc3f9159fb76f2decd54ea07e691d6d; implementation fc83c507a9d2d48cd41fe7f16472358ccb0600cf; workflow d950dc4ab0de639d5c3d344a52e5d66f3ef34edd. Run 49107945471 succeeded; artifact 16673483328: https://github.com/kkongiu/neuroevolution-lab/actions/runs/49107945471/artifacts/16673483328 . Original archive SHA256 97ef9d1c2d992a7cc1d2e2f6929e675b037d494af86913698ea2f9bc23c9e61b. Downloaded archive independently parsed with Python; 3456 unique rows, 9268138 realized of 10616832 scheduled steps, stock and net energy identities, early-window ledgers, terminal survival consistency checked on every row. All six paired intervals and two absolute thresholds independently recalculated, matching summary to 1e-12.

| Gate | Difference or absolute rate | 95% CI | Pass |
|---|---:|---|---|
| switch45 energy/localAdaptive | .01356913 | [.01159481,.01554346] | yes |
| switch45 energy/localFixed | -.01407700 | [-.01707974,-.01107425] | yes |
| switch45 survival/localFixed | -.140625 | [-.22814793,-.05310207] | no |
| switch30 energy/budgetFixed | .03835093 | [.03650504,.04019683] | yes |
| informative energy/localUniform | .00506278 | [.00364809,.00647747] | yes |
| null energy/localFixed | .02546175 | [.02419603,.02672746] | yes |
| switch45 absolute survival | .859375 | absolute threshold .90 | no |
| null45 absolute survival | 0 | absolute threshold .50 | no |

Five of eight. No candidate promotion. Switch45 survival counts out of 64: localFixed 64, costAdaptive 55, budgetFixed 54, localAdaptive 32, localUniform 8, contextual 0. Null45 all six arms died. Net energy per scheduled tick is not a survival-adjusted utility; report survival separately. The fixed rule refers to the outer arbitration; its inner contextual policy still learns. No evidence that innate strategies generally dominate or that general intelligence emerged.

## Macro-phase conclusion
LIFE132–145 experimental campaigns completed. LIFE132/133 no promotion; LIFE134-B 6/6 partial feedback; LIFE135 4/7 stock bridge; LIFE136 7/7 buffering diagnostic; LIFE137 8/8 scarcity; LIFE138 5/7 cost arbitration; LIFE139 6/6 contextual arbitration; LIFE140 4/6 temporal value; LIFE141 2/5 dynamic environment; LIFE142 feasibility diagnostic; LIFE143 4/5 local sensor; LIFE144 4/5 exploration cost; LIFE145 5/8 final validation. These are distinct diagnostics, not a series of promoted continuous controllers. Retain prior accepted baseline; no merge. LocalFixed is a strong reference in the discrete high-cost informative setting, not a universal winner. Future work should isolate exploration cost, partial observability, and feasibility with matched information, then independently validate in the original continuous ecology. No LIFE146 authorized by this closure. Raw archive is preserved in Actions and a downloadable chat copy; permanent repository binary copy not established by this commit.
