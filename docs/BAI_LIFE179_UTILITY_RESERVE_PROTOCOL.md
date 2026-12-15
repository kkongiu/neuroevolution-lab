# LIFE179 — Value the remaining energy, not just expected payout

15 December 2026. LIFE178 constrained forced exploration but did not show an advantage over none, and transfer still lagged simple controls in one shift. Rather than tune the exploration rate again, use no forced actions in all arms and separate the decision utility from the memory model. Reuse the same simulator, levels, silent shift, 24-unit floor, paid investment feedback and belief updates. Seeds 210000–210063, fixture 210900, 512 matched worlds, 131,072 scheduled opportunities. Tight is diagnostic only after LIFE177.

Candidate uses the LIFE178 adaptive belief but invests if the expectation of the *log utility of remaining reserve* beats the known reserve if waiting. Utility is log(1 + clip(reserve)/24), including the reserve cap; 24 is the fixed floor already in the simulator, not a fitted parameter. Input is initial/current reserve, earned replenishment, known upkeep, observed current price and estimated yield. It is not a transition planner; it never sees future outcomes. Matched controls include the same adaptive architecture with the old immediate expected-return choice; the same new decision rule using neutral and fixed transfer forecasts; and the conservative single-forecast risk control. All retain identical feedback rules and compute all banks, although policy choices create separate observation histories.

Eight fixed gates, paired t95 over seeds, regular primary:
1. Pooled within-seed terminal survival gains vs immediate choice, lower bound >0 across both shifts.
2. Same comparison by each shift lower bound >−5 p.p.
3. Terminal survival lower bound >−5 p.p. vs both utility-neutral and utility-fixed in each shift.
4. Same against the conservative risk control.
5. Terminal reserve lower bound >−15 vs immediate choice in both shifts.
6. Stable terminal survival margin −5 p.p. vs immediate choice.
7. Null terminal survival margin −5 p.p. vs utility-neutral.
8. Ledger with no forced actions and outcomes only for own investments.

Net energy, survival and reserve are separate. A positive result could count as evidence for decision utility within this task, not proof of transfer or a claim about continuous ecology. No integration with the original simulator or F65.
