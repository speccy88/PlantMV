# Coding Agent Kickoff Prompt — Feature 001

Copy the block below into Codex or Claude Code after initializing the repository with the desired Spec Kit integration.

---

Implement **Feature 001 — Data and Energy Foundation** only.

Read, in order:

1. `.specify/memory/constitution.md`
2. `AGENTS.md`
3. `docs/ARCHITECTURE_GUARDRAILS.md`
4. `docs/statistical-contract.md`
5. `specs/001-data-energy-foundation/spec.md`
6. `specs/001-data-energy-foundation/plan.md`
7. `specs/001-data-energy-foundation/tasks.md`
8. `specs/001-data-energy-foundation/checklist.md`

Complete the tasks in order, using the tests and acceptance criteria as the source of truth.

Do not implement any part of Features 002–010. In particular, do not add Streamlit, feature formulas, row filters beyond data-quality policies, OLS, PLS, PCA, PI Web API, CUSUM, FSU application, a database, or packaging.

The result must be a headless Python package and CLI that:

- imports CSV, XLSX, and Parquet;
- interprets target semantics explicitly;
- integrates MW into MWh correctly;
- handles `America/Toronto` and DST;
- produces hourly or daily prepared data;
- reports coverage, missing intervals, duplicates, and incomplete periods;
- saves a versioned preparation manifest and Parquet output;
- passes the Feature 001 acceptance checklist.

Stop after Feature 001 passes. Return a concise implementation summary, test evidence, generated artifact examples, and any open questions. Do not plan Feature 002 unless explicitly asked.

---
