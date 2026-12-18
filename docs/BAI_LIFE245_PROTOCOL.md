# LIFE245 — Does the contact signal add to a stronger energy baseline?
Preregistered 2026-12-18, simulated agents only. LIFE244 transferred the
frozen contact forecast, but the control did not know recent gross debit.
Net trend can mask expenditure after a meal. Test whether contact still
adds predictive information after accounting for both.

* 224 paired episodes of 120 s, two founder identities, native/local arms and
  doses 3/9. Fit seeds 285000–285015 with layouts 54101/54127; holdout
  285100–285111 with layouts 54133/54163. Initial founders and food schedule
  matched between arms; observational instrumentation must be bit-for-bit
  equivalent to uninstrumented episodes as enforced in LIFE223.
* At t=20/50/80 s for living founders, predict death or depletion by ≥10
  reserve units by t+30. Same target as LIFE242. Use strategy and anchor
  plus reserve, net 10-s trend, and sum of actual debits in [t−10,t).
  Measured simulation debit is a comparator, not a new implemented sensor.
* Add one bit: any wall or peer contact in that same past interval.
  Single-logit ridge models; intercept unpenalized, ridge .02, step .15,
  500 fixed deterministic batch updates, frozen transforms in source.
  Sham adds the same bit but fit labels for contact are permuted within
  strategy, anchor, dose and debit bins of 2 (seed 245009); apply both
  candidate and sham coefficients to the same untouched holdout features.
  Dose affects sham strata only, not the predictors.
* Gate: 12 held-out seeds, at least 432 windows, at least 50 events and
  50 non-events. Equal-weight seed-paired Brier gain ≥.01 vs debit baseline,
  lower 95% paired t bound positive against baseline and sham. No tuning
  on holdout. Record fit rows, coefficients, held-out rows and world ledgers.
* No closed-loop test, controller change, protection change or promotion.
