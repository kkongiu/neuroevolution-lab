# LIFE154 — isolate temporal forecast under the same reliance schedule

Frozen before evaluating seeds 170000–170063. LIFE153 found identical survivor counts for experience-weighted and clock-weighted forecasts (38/64 each in null/45), no evidence to justify more weight tuning. Keep the clock t/(t+64) fixed. Ask whether **time since last observation** matters to the forecast beyond learning an undifferentiated refill rate, and whether this holds when offers of refill arrive in clusters.

## Design

64 fresh paired seeds, stable/switch/null generation unchanged from LIFE153, plus a clustered version of the same null tape. In each nonoverlapping 16-tick window move whole three-zone refill vectors together, sorting by total offered refill: largest first in even windows, last in odd windows. This retains the exact multiset of simultaneous offers per window, every zone's offered total, cues and action draws; it changes offer spacing and timing. Cap-one stock means actual available food and waste can differ. The burst stress is not a pure shift of realized food or a new type of informative cue; report outcomes and discard separately. Across four profiles, two movement costs 15/45, and eight arms: 4,096 worlds and 12,582,912 scheduled decisions.

The candidate is exactly LIFE153 Clock (timeRamp), using the learned six-bin, age-conditioned forecast and the fixed clock ramp. New ClockPooled and ClockFrozen use that same t/(t+64) at every tick and the same visits, state/update budget and policy code: predictions for stocks not already known full use the pooled arrival estimate or .5 respectively; known-full predictions remain 1. The underlying counts are maintained in both controls, with no counterfactual feedback. Reference arms are LocalFixed, Zero, fixed-.5 temporal Forecast, fixed-.5 Rate, and Experience, all unchanged. Policy trajectories and samples may diverge after choices; contrasts estimate effects of using the respective prediction in a closed loop, not calibration on matched visits. The unaged and aged models differ in effective estimation degrees of freedom even though allocated state is matched. Cost 15, stability and specimen-level prediction diagnostics are descriptive.

## Seven gates, all required

Per-seed paired two-sided t95, df63, strict lower bound where applicable. Net energy = accumulated resource payoff / (100 × 3,072 scheduled ticks), including worlds that die early.

1. Null/45 timeRamp survival at least 32/64.
2. Null/45 timeRamp net energy above ClockPooled.
3. Null/45 timeRamp net energy above ClockFrozen.
4. Burst/45 timeRamp net energy above ClockPooled.
5. Burst/45 timeRamp survival noninferior to ClockPooled, margin −5 percentage points.
6. Switch/45 timeRamp survival noninferior to fixed-.5 temporal Forecast, margin −5 percentage points.
7. Switch/45 timeRamp net energy noninferior to fixed-.5 temporal Forecast, margin −.005.

Check completeness, exact paired tapes, stock and energy ledgers and actual execution. Do not select or refit parameters from this run. Failure versus pooled under the same ramp counsels against further reliance tuning until the source of the apparent temporal benefit is identified. If successful, repeat with multiple spacing mechanisms and independent seeds before any continuous-arena bridge. No promotion or changes to original simulator, F65, ES or main.
