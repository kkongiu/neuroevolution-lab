# LIFE155 — can the clustered-food stress be survived at all?

Protocol and decision rule frozen before evaluating seeds 171000–171063. LIFE154 found 0/64 survivors for each controller when refill was clustered and movement cost 45; this does not establish that the task is impossible. Do not tune a controller until we know the feasible ceiling.

Use the LIFE154 pinned two tape generators (null, burst), horizons 3,072, costs 15, 30 and 45, 64 fresh paired seeds, 384 worlds. Cap-one stock in three interchangeable zones, full starting stocks, start in zone zero with energy 2,700 capped at 5,000. Each tick offers refill, capped locally at one; the action freely stays or chooses another zone, consumes up to one unit on arrival, pays 40 basal and the fixed movement cost if moving, gains 110 per unit, and stops on energy ≤0. No other restrictions or information changes for the online TimeRamp reference, reused unchanged; cost 30 is an additional diagnostic step, not a modified LIFE154 gate. Retain the tape hashes and the optimal longest viable action string plus replay ledger for each world.

The computational upper benchmark knows the complete tape. Forward dynamic programming retains the greatest viable energy at each of 24 states (zone × three-bit stock mask); smaller energies at the same state and tick are dominated because the energy update, including the cap, is monotone and death is absorbing. It therefore finds maximum feasible lifetime and, at that horizon, maximum terminal energy. An independent backwards recurrence computes the minimum initial energy permitting completion under the same cap, censoring impossible above 5,000. The full-horizon decisions must agree; test both against short exhaustive enumeration and replay each witness with the separate array-stock implementation. The online trajectory must never exceed the bound; exclude its terminal fatal tick from its viable lifetime. Any discrepancy invalidates the run. Neither offline oracle is an agent or feasible information source for a live policy.

## Decision rule

- Zero feasible among clustered cost-45: that panel was physically unviable; do not reward or penalise controllers for complete survival there. Test a new held-out spacing or energy bracket.
- 1–31 feasible: the panel is mixed and mostly unviable even with foresight; assess only with separate oracle-feasible and infeasible strata defined before seeing agent outcomes. An easier bracket may give more diagnostic power.
- At least 32 feasible: the environmental rules permit survival on at least half the panel, but foresight is privileged; the next useful comparison must separate the value of current observable stock from perfect future knowledge before further policy development.

No promote/pass score for any controller and no evidence on the continuous arena, original simulator, ES or F65. Do not alter the previous campaign or its criteria.
