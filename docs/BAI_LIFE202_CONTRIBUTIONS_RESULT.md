# LIFE202 — Single components

16 December 2026. Source bdb15c9dd20774d666f6f0be51f8e113ce590453. [Execution 49760381722](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49760381722), general Validation 49760381588. 3,584 ledgers; 64 independent seeds, 512 matched environment cells, all survived. **4/4 diagnostic validity gates passed**; no scientific promotion.

Direct minus alternative on net per tick, non-null conditions, paired over seeds (95% interval):
- Frozen updates +0.00857 [0.00450, 0.01264]; fixed prior +0.03341 [0.02833, 0.03850]. In the early change window against fixed, -0.02452 [-0.03825, -0.01079]; against frozen, inconclusive.
- No local cue +0.00258 [-0.00009, 0.00525] overall; early after regime change +0.02615 [0.01460, 0.03770]; null exactly tied.
- No reserve valuation bundle +0.00129 [-0.00119, 0.00377]; inconclusive, not equivalence.
- Integrated planner +0.01806 [0.01348, 0.02264] for direct; direct used about 146 fewer scoring nodes per trial, with early contrast inconclusive. Oldest +0.03670 [0.03076, 0.04263] for direct; early contrast favored oldest.

The cue's early value despite an inconclusive full-window contrast, together with the replicated cost of the planning variant, motivates a planning × cue factorial. This is diagnostic work on known-map 2D and does not establish a general advantage, a matched-compute result or an effect in the original ecology. Intervals exploratory except for declared validity gates.

Artifact 16981311001, SHA-256 1b022080eb693240e6109a4a9027ff6618c2797421fc67ac8e237fa883662512. Pinned-source replay produced identical summary; only warm-up weights differed in ledgers (≤2.78e-17). Independent Python verification of 72 intervals and four gates. Run python reports/life202/verify.py.
