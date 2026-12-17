# LIFE223 — Passive attribution of time and debit (2026-12-17)
After LIFE222, identify whether contact-associated steps warrant a later
controlled intervention, not whether contact causes the energy deficit.
Reuse the unmodified LIFE222 trial API. Fresh seeds 263000–263011, layouts
49157/49271, dose 5/12, native and local steering, 240 s: 96 episodes.
No predator, offspring or topups; same founders and pulse plans per pair.
Record per active founder/tick: actual movement debit, path before peer
separation and realized endpoint displacement, wall and peer flags, contact
onsets per founder, food count just before feeding, and own realized gain.
Use mutually exclusive steps: both contacts, peer only, wall only, no-contact
meal, no-contact no meal (split by food present). Meals on contact steps
remain in their contact category. No-meal ticks are not necessarily wasted.
Also report results per founder-active second, not only per episode, and
report path recovery lost to any peer rollback separately from debit.
No inference about visibility from food presence, and no contact causal
inference from matching, stratification, percentages or cost shares.
Predeclared audit gates: physical equality with unobserved trial for each
fresh episode; full unique matched grid; reconcile costs, gains and peer
ticks to ledger; valid finite movement and no missing/duplicate step;
recompute categories and reproducible summary from the raw artifact.
Interpretation: report each layout/dose separately and compare paired
local/native rates descriptively. A contact-focused follow-on is supported
only if either exclusive contact type (including both in that type's total)
accounts for at least 10% of actual debit in at least 3/4 layout/dose cells
for either arm, or peer rollback accounts for at least 10% of pre-separation
path in at least 3/4 cells for either arm. Otherwise use this as a diagnostic
only and target general locomotion; no controller promotion from this audit.
