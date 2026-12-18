# LIFE243 — recent own meals as a prospective foraging signal
Preregistered 2026-12-18. Simulation only. LIFE242 shows contact history
forecasts reserve risk; it does not say where or when food will be acquired.
Test a separate low-cost history feature for food, using only own observed
meal events, not future supply or the observer's food count.

* Native and local fixed strategies, doses 5/12, 120 s, two founder identities.
  Crossed fit seeds 283000–283015, layouts 53917/53923; holdout 283100–283115,
  layouts 53939/53951. Exactly 256 episodes. Match initial conditions and food
  schedules between strategies; instrumented replay must equal ordinary run.
* At 20/50/80 s for each still living founder, predict any meal in [t,t+20).
  Death without a meal is a negative outcome. Candidate signal: any own meal
  in [t−20,t). Neither future timings nor unconsumed food enter predictors.
* Base cells: strategy, anchor, reserve bins of 30, last-10-s reserve trend
  (<−3, [−3,+3], >+3), and any contact in [t−10,t). Baseline and added
  binary split use eight prior pseudo-observations. Use baseline unchanged
  if either calibration subgroup has fewer than three rows. Sham shuffles
  only the fit bits within cells (seed 243009), same supports and priors.
* Primary gate requires 16 held-out seeds, at least 384 eligible windows and
  ≥25% supported; equal-weight seed-paired Brier gain ≥.01 vs baseline,
  lower 95% paired t bound >0 against baseline and sham. This is diagnostic,
  not a planning or intervention test. No fitting/tuning on holdout.
* Export world ledgers, fit rows, holdout probabilities and summary. No
  changes to physics, controller, budgets or protected branches.
