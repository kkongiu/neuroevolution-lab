# LIFE203 — Planning × cue: negative interaction

16 December 2026. Source e9ad9ecaba2f4a22ae0824d0b3d9b229599c0657. [Execution 49771363232](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49771363232), Validation 49771363693. 2,048 ledgers, 64 fresh seeds and 512 matched environment cells; all survived. **5/5 diagnostic controls passed**.

Prespecified difference of differences (effect of planning with cue minus its effect without cue), non-null net per tick: **−0.00807 [−0.01229, −0.00384]**, paired 95% interval. Planning net effect was −0.01717 [−0.02132, −0.01301] with cue and −0.00910 [−0.01192, −0.00628] without cue. Early after changes, descriptively, planning without cue +0.03741 [0.02233, 0.05249], with cue −0.00164 [−0.01764, 0.01435]. Direct cue benefit early was +0.02495 [0.01444, 0.03547]. The planner evaluated about 145 additional scoring nodes per trial; nodes are not CPU parity. Null interaction −0.00114 [−0.00160, −0.00068] is inside the preregistered ±0.025 interval, not exact equality. No model promotion.

Conclusion limited to this planner, cue, and known-map 2D ecology: combining capabilities worsened average net compared with their separate effects. The early diagnostic suggests a falsifiable alternative: keep the cue for direct choices and test invoking planning only in its absence, against direct and an observation-independent activation control. No claim about unknown maps or original ecology.

Artifact 16985433778, SHA-256 a6bd66c45af5f8a71013a081bf1fef7040276de3c756806ad180d7ff429659da. Pinned-source replay produced identical summary; only warm-up weights differ in raw ledgers (≤2.78e-17). Independent Python verification of 50 paired intervals and five gates; run python reports/life203/verify.py.
