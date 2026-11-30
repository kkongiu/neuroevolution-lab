# Mandatory agent instructions — NeuroEvolution Lab

Read PROTOCOL.md before changing simulation, reproduction, genetics, ecology, or experiments.

- Never claim genealogy, regression coverage, or experimental validity without inspecting code and executing relevant tests.
- Preserve prior raw results, seeds, configs, commit SHA, and reports. Never silently overwrite experimental evidence.
- Every new offspring must have stable unique identity, parent references, generation, genome, and mutation provenance; genealogy must survive JSON serialization and reload. If missing, treat as a blocking gap.
- Every behavior change requires a deterministic regression test and a comparison with a documented baseline. Distinguish intended ecological changes from software regressions.
- Use fixed-seed unit/integration tests for PRs and separate longer, statistically replicated campaigns for scientific release.
- Do not silently tune frozen test seeds or thresholds after viewing results.
- A failed or missing mandatory test blocks promotion. Do not bypass checks or declare completion.
- Every experiment report must identify commit, configuration, random seeds, lineage integrity, test commands and outcomes, limitations, and artifact paths.
- Before work: inspect existing implementation and report gaps. After work: report exactly what was run, what passed, what failed, and what remains unverified.
