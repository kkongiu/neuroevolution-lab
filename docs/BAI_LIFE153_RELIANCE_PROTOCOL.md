# LIFE153 — observation count, clock, and fixed reliance

Protocol frozen before evaluating seeds 169000–169063. Parent evidence: LIFE152 archive `8afedeb1899bd7cf0b3df3107e67200b839ee927`. In LIFE152 the exploratory observation-count arm had 26/64 survivors in null/45 and mean realized weight .956; neither superiority nor the reason for that outcome was established. The candidate here is this exact arm, not a new reward-sensitive trust estimator.

Keep the LIFE152 three-zone, capacity-one simulator, paired tapes and resource/energy rules; 64 fresh seeds × stable/switch/null × movement costs 15/45 × 8 arms × 3,072 scheduled ticks = 3,072 trials and 9,437,184 scheduled ticks. Exactly the same temporal estimator, information and controller for the three contrast arms; only the forecast coefficient differs. The candidate sets it to n/(n+32), where n is the cumulative number of updates to the predictor, including eligible local and arrival observations, not number of rewards. Two separate controls: .95 from tick one (parent candidate's late/high reliance approximated by a constant), and t/(t+64), an open-loop clock starting at t=1 with nominal half-saturation matching the candidate at 0.5 updates/tick. This clock is a prechosen approximation, not fitted to survival or trajectories; different ramps cannot all be ruled out. No extra cues or unchosen outcomes for any arm. The other arms retain LIFE152's LocalFixed, Zero, fixed forecast .5, pooled Rate, and TrustSkill. No tuning on new seeds. Record realized weights over ticks 1–128 and across each trajectory; aggregate with equal world weight. Differences in survival can change the support of these descriptive averages.

Seven primary criteria, all required; compute paired t95 intervals on per-seed contrasts (df63, strict lower bound except the inclusive absolute criterion). Net = accumulated energy delta / (100 × 3,072 scheduled ticks), including worlds that terminate early. Primary candidate must:
1. Survive at least 32/64 null/45 worlds.
2. Exceed constant .95 survival at null/45.
3. Exceed the clock-ramp survival at null/45.
4. Exceed Rate net energy at null/45.
5. Be noninferior to fixed forecast .5 at switch/45 in survival (−5 percentage points).
6. Be noninferior to fixed forecast .5 at switch/45 in net energy (−.005).
7. Be noninferior to fixed forecast .5 at null/45 in net energy (−.005).

Report absolute and relative effects, all gates, ledger and completeness checks; a confidence interval crossing the relevant bound is not equivalence. If a fixed control already explains the result, stop attributing it to experience-dependent weighting. If all gates pass, do an independent confirmation before considering a transfer; this simplified computerized model is not the continuous arena or F65. No change to prior experiments, main, or ES.
