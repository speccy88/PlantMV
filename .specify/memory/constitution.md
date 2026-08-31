# Plant Energy Modeler Constitution

**Version:** 2.0.0
**Ratified:** 2026-08-29
**Last amended:** 2026-08-29

## I. Useful prototype first, progressive hardening later

The first duty of the project is to deliver a working tool that helps one engineer find and compare M&V models.

- Features 001–004 MUST remain the complete P0 prototype boundary.
- Development MUST stop after Feature 004 unless a later feature is explicitly authorized.
- Future product possibilities MUST be preserved through clean boundaries and versioned data, not by implementing future infrastructure early.
- A future brief MUST NOT force an abstraction into the current feature unless the current feature has a concrete need for it.

## II. M&V defensibility over metric optimization

The application exists to create models that can be understood, reproduced, and defended—not merely models with the largest in-sample R² or smallest error.

- Every candidate explanatory variable SHOULD have a documented process rationale.
- Variables that may absorb the effect of an energy-saving action MUST be identified as intervention-sensitive before an official savings claim is made.
- Filters MUST NOT be automatically optimized merely because removing observations improves model statistics.
- Model comparison MUST show more than one metric and MUST include later-period performance when a validation period is available.

## III. OLS and PLS are first-class linear modeling methods

The application MUST support OLS and PLS as peer modeling choices.

- OLS MUST provide its conventional coefficient inference and residual diagnostics.
- PLS MUST provide latent-component information, coefficients in original variable space, VIP, residuals, and prediction metrics.
- OLS t-statistics and p-values MUST NOT be fabricated or copied onto PLS coefficients.
- Strong multicollinearity SHOULD prompt a fair OLS-versus-PLS comparison, not an automatic method choice.
- PCA remains an optional exploratory method and is not part of P0.
- Formal Hydro-Québec acceptance criteria for PLS inference remain an open decision until confirmed.

## IV. Time and energy semantics are invariants

Power and energy MUST never be interchanged implicitly.

- `JIW-TOT-9000` is initially configured as an electrical power target in MW unless source metadata proves otherwise.
- MW-to-MWh conversion MUST use actual interval duration and declared source semantics.
- The application MUST distinguish interval-average power, instantaneous power samples, and already-integrated interval energy.
- Plant-local time MUST use an IANA time zone, initially `America/Toronto`.
- Day aggregation MUST handle 23-hour and 25-hour daylight-saving days and MUST NOT assume every day is 24 hours.
- Lags MUST be explicit about direction and period.

## V. One deterministic and inspectable pipeline

The effective processing order MUST be explicit and reproducible:

```text
source data
→ timestamp normalization
→ interval interpretation and aggregation
→ feature recipes
→ filter recipes and included-row mask
→ chronological split
→ model fit
→ diagnostics and export
```

- Displayed results MUST come from saved configuration, not hidden UI state.
- Project files MUST contain a schema version.
- P0 MAY use simple JSON and Parquet files; a database is not required.
- Manual exclusions MUST retain a reason and affected timestamps.

## VI. Testing is proportional to risk and milestone

P0 MUST test the calculations most likely to invalidate an M&V result:

- MW-to-MWh integration;
- time-zone and DST behavior;
- lag alignment and filters;
- chronological splitting;
- OLS parity with a trusted library;
- PLS parity with a trusted library;
- save/load reproduction.

P0 does not require enterprise-wide coverage targets, performance labs, installer tests, or every theoretical edge case. Those belong to Feature 009 unless a P0 defect demonstrates an immediate need.

## VII. Safe and modest feature engineering

P0 feature creation MUST use structured, whitelisted recipes.

- Arbitrary Python `eval`, imports, attribute access, file access, and network access are prohibited.
- P0 supports only the operations named in Feature 002.
- Divide-by-zero, missing-value, lag, and rolling-window behavior MUST be explicit.
- Feature lineage MUST identify source columns and the operation used.
- A comprehensive unit engine is optional later; P0 stores and displays unit labels without pretending to prove dimensional correctness.

## VIII. Local-first and maintainable by one engineer

- The reusable core MUST not depend on Streamlit.
- Modules MUST have obvious responsibilities and avoid framework-like indirection.
- Direct PI connectivity, authentication, plug-in systems, microservices, job queues, server databases, and telemetry are prohibited in P0.
- Real plant data, PI credentials, and generated project files MUST stay out of source control.
- The prototype interface SHOULD be French-first while internal identifiers remain stable English names.

## Governance

This constitution governs specifications, plans, tasks, and implementation.

A later feature may harden or extend the product, but it MUST preserve existing project data through a documented migration or explicitly identify a breaking change.

Amendments require:

1. a written rationale;
2. impact on current prototype users and saved projects;
3. updated specifications and tests;
4. a semantic version increment.

The following are non-negotiable review gates: power/energy correctness, OLS/PLS statistical honesty, deterministic processing order, explicit scope boundaries, and the stop gate after Feature 004.
