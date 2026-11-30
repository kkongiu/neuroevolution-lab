# MutantFly scientific governance protocol (v1, 2026-11-30)

## Status
This document specifies required controls; it does NOT certify that genealogy or the regression suite is already implemented. Audit existing branches and JSON outputs before marking controls operational.

## 1. Genealogical provenance
Each organism requires globally unique ID, birth generation/time, parent IDs (or explicit founder), genome, inherited and novel mutation records, and experiment/run ID. Store lineage in durable, versioned JSON/JSONL; append rather than overwrite raw events. Tests must check unique IDs, valid parent references, parent birth preceding offspring, no cycles, generation consistency, mutation provenance, and full ancestry traversal after save/reload. Verify extinction/restart and multi-run ID collision cases. Keep a migration strategy for legacy records lacking ancestry.

## 2. Regression gates
Fast PR checks: syntax/import, existing unittest suite, deterministic fixed-seed physics/movement/metabolism/reproduction/predation checks, serialization round-trip, genealogy invariants, and reproducibility where supported. Tests for features not yet implemented must be marked MISSING, not PASS.
Long validation: replicate preregistered baseline scenarios across independent seeds, including predator-free control, with comparable parameters. Report survival curves, birth/death counts, mutation inheritance, and uncertainty. Treat R33C extinction as an unresolved hypothesis, not a confirmed bug.

## 3. Experiment manifest and immutable evidence
Every run must emit a manifest with experiment ID, UTC timestamp, commit SHA, environment, configuration, seed(s), code version, schema version, baseline ID, commands, outputs and hashes. Preserve raw outputs and failure logs. Compare only matched conditions. Never overwrite old campaigns; use distinct run directories.

## 4. Promotion policy
- PR: mandatory fast checks green and documented review.
- Scientific release: fast checks + long campaign + lineage integrity + signed-off validation report.
- Any missing/failed mandatory check means BLOCKED. No scientific claims from unvalidated campaigns.
- GitHub branch protection/rulesets must require CI status; a workflow file alone cannot enforce merge protection.

## 5. Required audit
Inspect main and active R28–R33 branches, existing JSON/JSONL formats, regression scripts, workflows, and test execution history. Record evidence for each requirement as VERIFIED / IMPLEMENTED-UNTESTED / MISSING. Do not silently assume a passing unittest suite proves genealogy completeness.
