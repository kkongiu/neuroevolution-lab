# LIFE244 — frozen contact forecast on shifted toy worlds
Preregistered 2026-12-18; simulation only. LIFE242 showed predictive value
on its own held-out seeds. Test whether the same fitted rule transports
without recalibration; the goal is not to change contact behavior.

* Freeze LIFE242 fit sufficient statistics from artifact 17207212601:
  SHA-256 of table `d23a179518b91cb18f0de84df4a9891e0b7f93112dbf5110e3a1dec46072bdaa`.
  Generator uses only fit outcomes; the replay reproduces all 576 old
  held-out probability triples, with unchanged fallback and sham calibration.
* Fresh seeds 284100–284111 and layouts 54011/54037/54059, food doses 3 and 9
  (original 5 and 12), frozen native/local arms, 120 s, two founder identities.
  Exactly 144 matched worlds; observer identity checks unchanged. No
  controller, initial reserve, protection, or simulator edits. This varies
  layout seeds within the same generator, not the class of ecology.
* At 20/50/80 s for surviving founders, predict death or reserve drop ≥10
  by +30 s. Baseline uses arm, anchor, reserve and last-10-s trend. Added
  signal: any wall/peer contact in the preceding 10 s; shuffled-contact
  control and fit-cell support frozen from LIFE242.
* Gate: at least 288 eligible windows, 12 held-out seeds, at least 25%
  supported, seed-paired Brier gain ≥.01 vs baseline and lower 95% paired t
  bound >0 against baseline and sham, and nonnegative baseline gain in every
  dose × arm stratum. No tuning or fit on shifted outcomes.
* Export world ledgers, holdout probabilities, and summary only. Passing
  supports prediction in this defined shift, not a sensor or intervention.
