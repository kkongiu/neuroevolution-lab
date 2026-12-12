# BioMatter ES — independent exploratory branch
2026-12-12 CET. Branch cut from LIFE118 research commit 2ea60c38a9e00390bbd40ee8ae825ac23bf63b6b.
Reference: Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning, arXiv:2509.24372. Transfer of the optimization idea, not replication of the LLM results.
Keep the original LIFE branch and main unchanged. Independent ES numbering, no merge or promotion without evidence.
Proposed milestones (not yet executed):
- ES001: expose bounded heritable parameters of the existing controller and verify default behavior against LIFE118 fixtures.
- ES002: small mirrored Gaussian perturbation ES, deterministic seeds, equal evaluation budgets versus random search.
- ES003: exploratory population 30, up to 100 generations subject to measured compute budget; optimize preregistered ecological fitness including survival, food and energy; compare simple instinct and frozen LIFE controllers.
- ES004: ablations, evolved parameters with/without within-life plasticity; distinguish inheritance from individual learning.
- ES005: sealed independent environments and seeds, compare paired uncertainty, report failures and costs. No promotion without a meaningful advantage over matched controls and instinct.
Fitness weights, parameter bounds, selection rules, held-out environments, and compute budgets must be fixed in a prospective protocol before running. Existing LIFE118 negative result remains intact. No experiments have been performed on this branch yet.
