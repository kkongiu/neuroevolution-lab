# LIFE128 — learned immediate event memory results
2026-12-12 CET. Protocol 4bc281dfe8fe4213fb2ee38d8712ec72126de2b1, implementation a252e73cb771e61be0dde916f531a2c57e6bc278. 66 preliminary fixtures (39780 decisions), including exact reference equivalence and pre-ablation identity. All 1728 full ecological trials, 7,054,495 decisions archived. All ledger gates passed. No tuning or merge.

| Sensor | Candidate survival | Event1 survival | Event2 survival | Lag survival | LateOff survival | Failure2 survival | Event2 fitness | Decisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Visible | .9921875 | .9921875 | 1 | 1 | 1 | .9921875 | .84027207 | 2741157 |
| Combined | .984375 | .984375 | .9765625 | .9765625 | .9765625 | 1 | .81462832 | 2709297 |
| Hidden | .1484375 | .4765625 | .6015625 | .4140625 | .578125 | .984375 | .53538561 | 1604041 |

Primary hidden paired fitness event2 minus candidate +.34338766 (95% CI [.27657604,.41019928]); minus lag +.14888779 ([.07547362,.22230197]); minus failure2 -.27763522 ([-.32487727,-.23039317]). Survival NI vs failure2 -.3828125 ([-.44751928,-.31810572]); food NI -.09032552 ([-.10958176,-.07106928]). Two of five efficacy gates passed: overall promotion failed. Secondary late-off contrast +.02548730 ([.01036876,.04060585]); this is a paired intervention with potentially survivor-dependent exposure, not a pure recall-only test. Other conditions descriptive: event2 vs candidate visible +.00914255 ([-.00211650,.02040159]); combined +.00367113 ([-.02038718,.02772944]). No significant advantage over the original adaptive candidate in those conditions. No multiplicity-adjusted secondary conclusions. The lag control is not exact marginal matching. Event representation, prior and decay were designed externally; only action-conditioned estimates are acquired online. No long-delay memory or spontaneous invention of representation demonstrated.

Interpretation: in the hidden regime the learned event predictor compensates partially for missing stock information, with a meaningful contribution from recent rather than stale events, but remains below simple programmed reflex. Next ES009: compare matched-budget optimization of memory mechanisms against random search, retaining LIFE128 and simple reflex controls. LIFE129 separately test learned associations across delayed cues with negative controls and held-out intervals.

Raw reports: reports/life128_hidden_2026-12-12.json (fdbe31ef0efe9e15e927d7daad646a63f4540c56); visible (3324455a1048606ee5612c138aa19aea08c7f33b); combined (a3b4dc90f0ecfe5e80a2d4555d37f6ed94f2d05e).
