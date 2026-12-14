# LIFE156 — seeing current food is sufficient for this policy

14 December 2026. Preregistered commit `79af2755ddd1cba076dfa43668fdad8220368ea2`; [experiment](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49210045649), job 151387384588, and Validation 49210045523 succeeded. 384 worlds, 64 fresh paired seeds (172000–172063), six cells, 1,536 arm records. CI ZIP SHA-256 verified; independent Python audit recalculated all 12 paired intervals within 1e-12, 768 causal ledgers, all six cell summaries and all three decision gates. The audit checks stored tape hashes agree across movement costs; it does not regenerate them or replay the action trajectories.

| Refill | Move cost | Visible | Hidden | TimeRamp | Hindsight |
|---|---:|---:|---:|---:|---:|
| Unclustered | 15 | 64 | 64 | 64 | 64 |
| Unclustered | 30 | 64 | 0 | 64 | 64 |
| Unclustered | 45 | 64 | 0 | 42 | 64 |
| Clustered | 15 | 64 | 2 | 61 | 64 |
| Clustered | 30 | 64 | 0 | 8 | 64 |
| Clustered | 45 (primary) | **64** | **0** | **0** | **64** |

Counts are full-horizon completions out of 64. In the primary cell, visible completed all 3,072 ticks; hidden averaged 129.05 viable ticks and TimeRamp 261.23. The paired lifetime gain vs hidden is 95.80 percentage points of the horizon (95% paired t interval 95.61–95.99). All 64 survival pairs are discordant in the same direction. The preregistered t interval for this discrete contrast is degenerate at +100 pp in the sample, not a population guarantee.

**3/3 criteria passed.** The policy sees all three zones' current stocks with no cost, delay or error. This display alone is enough for the fixed greedy policy to complete these sampled discrete worlds, without future information. It does not show that memory is unhelpful, that a hidden-stock policy cannot solve the task, or that its energy reserve matches hindsight. The hidden arm's fixed recency estimate is deliberately simple; TimeRamp materially outlives it in the primary cell. No controller promoted, and no implication for the continuous arena.

**Next:** freeze the scoring and world dynamics and vary the information budget on fresh seeds: local stock only, plus one pre-action remote reading with matched pilot and placebo schedules, and the full vector. Keep hidden fallback and TimeRamp; evaluate survival and net energy before making a claim about sensing or memory. Preserve old criteria.
