# Agent Instructions

This repository is a specification package. Follow the numbered feature sequence and do not treat the long-term roadmap as permission to build everything.

## Required reading order

1. `.specify/memory/constitution.md`
2. `docs/ROADMAP.md`
3. `docs/PROTOTYPE_DEFINITION_OF_DONE.md`
4. `docs/ARCHITECTURE_GUARDRAILS.md`
5. `docs/statistical-contract.md`
6. the active feature directory only

## Scope control

- Implement only the explicitly authorized feature.
- Feature 001 is the initial active feature.
- Do not create code for Features 002–010 while implementing Feature 001.
- Do not add a database, PI connection, PCA, automated model search, CUSUM, FSU workflow, installer, authentication, or plug-in system during P0 unless the active feature explicitly requires it.
- Do not create generic abstractions for hypothetical future features.
- Stop after the active feature acceptance checklist passes and produce a concise handoff.

## Architecture rules

- Put reusable logic in a normal Python package under `src/plant_energy_modeler/`.
- Streamlit code, introduced only in Feature 004, may call the core but the core must not import Streamlit.
- Use typed Pydantic configuration models and versioned JSON project files.
- Use Parquet for prepared datasets and masks.
- Preserve the deterministic pipeline defined by the constitution.
- Keep modules small and directly named for their responsibility.

## Statistical rules

- Treat OLS and PLS as first-class linear model options.
- Do not invent PLS t-statistics or p-values by reusing OLS formulas.
- Compare OLS and PLS on the exact same complete-case observations and chronological split.
- Label Hydro-Québec guide requirements separately from application heuristics and stakeholder guidance.
- Do not claim a PLS model is formally Hydro-Québec qualified until the open PLS acceptance question is resolved.
- Do not optimize filters or variables automatically in P0.

## Data and safety rules

- Never commit real PI credentials or plant data.
- Never assume `JIW-TOT-9000` is MWh; source semantics must be configured.
- Never hardcode UTC−5. Use `America/Toronto` or the configured IANA time zone.
- Never silently impute missing data or treat missing values as zero.
- Manual exclusions require a reason.

## Verification required for every active feature

- Run the active feature test suite.
- Run formatting, linting, and type checks defined by the active plan.
- Confirm every acceptance item with evidence.
- Record known limitations instead of concealing them.
- Review the in-app tutorials and documentation with every change. Update the affected tutorials and documentation in the same commit as the implementation. When a user workflow changes, update the control labels, click instructions, and screenshots, then verify the illustrated steps in PlantMV.

## Stop conditions

Stop and request a decision when:

- the source semantics of a target cannot be determined or configured safely;
- a requested PLS compliance claim depends on unresolved Hydro-Québec criteria;
- the feature requires a breaking project-schema change not covered by a migration;
- implementation pressure would cross into an unauthorized feature;
- numerical parity cannot be explained.
