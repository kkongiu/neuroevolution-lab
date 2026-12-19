# BAI LIFE262 — meal-credit and satiety ledger

## Purpose

LIFE261 found a reliable increase in meal events under the coarse terminal bearing, but
not a reliable increase in credited food energy. LIFE262 is a passive diagnostic that
locates the conversion loss without changing movement, sensing, learning or protection.

## Frozen design

- Arms: `local` and `coarse`, exactly as implemented in LIFE259.
- Fresh controller seeds: `302100` through `302111`.
- Fresh layouts: `56107` and `56131`.
- Food dose: 3 units per scheduled pulse; regular 20-second pulse schedule.
- Episode duration: 720 physical seconds.
- Sample: 24 matched groups, 48 episodes and 48 matched founder comparisons.
- Common-time rule: compare only complete 60-second windows lived by the same founder in
  both arms. Deaths remain explicit endpoint outcomes.

## Passive ledger

For every consumed food unit record:

- energy immediately before and after feeding;
- nominal value (12 energy units);
- credited gain;
- cap loss (`12 - credited gain`);
- whether credit was partial;
- satiety motivation immediately before and after feeding.

At every physical movement tick record the ordinary controller-command magnitude and the
counterfactual magnitude after the existing satiety multiplier. Collision and thermal
overrides are not attributed to satiety. The resulting suppression fraction describes the
ordinary drive removed by the existing satiety rule; it is not physical distance.

## Effects and interpretation

All primary contrasts are coarse minus local and use seed-level aggregation over the two
layouts and two founders, with a two-sided 95% t interval over 12 seeds.

- `cap_loss`: cumulative nominal energy discarded at the energy ceiling.
- `credited`: cumulative energy actually added by feeding.
- `partial_meals`: number of meals credited below 12 units.
- `suppression_fraction`: baseline-command-weighted fraction removed by satiety.
- `motivation_drop`: cumulative immediate reduction in the satiety multiplier caused by
  meals.

Prospective labels:

1. `energy_cap_loss` if meals and cap loss have positive lower bounds while credited gain
   does not.
2. `satiety_feedback` if meals and suppression fraction have positive lower bounds.
3. `credited_but_variable` if meals and credited gain have positive lower bounds but no
   conversion-loss label applies.
4. `mixed_or_unresolved` otherwise.

LIFE262 cannot promote a controller and cannot justify a new movement treatment. Any later
learning experiment must be separately preregistered after this ledger is closed.
