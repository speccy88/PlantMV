# Revision Changelog

## 2.0.0 — Progressive prototype-to-product restructuring

This revision replaces the original all-in-one `001-energy-model-workbench` package with a numbered, gated roadmap.

### Product scope

- Defined P0, P1, and P2 milestones.
- Established **WORKING PROTOTYPE COMPLETE AFTER FEATURE 004**.
- Reduced immediate work to four bounded features.
- Converted professional capabilities into optional future briefs instead of current implementation tasks.
- Added an explicit authorization and stop workflow.

### Architecture

- Replaced the P0 PySide6 requirement with a simpler Streamlit prototype.
- Preserved a UI-independent Python core so PySide6 or another interface remains possible later.
- Removed P0 requirements for DuckDB, installer packaging, plug-in architecture, authentication, and enterprise audit infrastructure.
- Retained versioned JSON configuration and Parquet data as inexpensive future-proofing measures.

### OLS and PLS

- Promoted PLS from exploratory-only status to a first-class linear regression method.
- Added direct stakeholder guidance from Jeffrey Byrns, Hydro-Québec, concerning multicollinearity and industrial robustness.
- Preserved OLS inference requirements.
- Explicitly prohibited invented OLS-style t-statistics and p-values for PLS.
- Added a formal open decision concerning Hydro-Québec’s accepted PLS significance and CV(RMSE) methodology.
- Required fair OLS/PLS comparison on identical rows, variables, and chronological split.

### Statistical contract

- Corrected malformed LaTeX/control characters in beta and rho expressions.
- Distinguished shared prediction RMSE from OLS regression/Hydro-Québec-oriented CV(RMSE).
- Confirmed the simplified FSU equations from the supplied Hydro-Québec guide:
  - monthly: `0.73783 × CV(RMSE) / F`;
  - daily: `0.12052 × CV(RMSE) / F`.
- Marked FSU and CUSUM as known but deferred to Feature 006.
- Preserved the guide’s strict thresholds and separated them from advisory VIF/DW displays.

### Data and time

- Added explicit target semantics for interval-average power, instantaneous samples, and interval energy.
- Added IANA time-zone and configurable plant-day boundary concepts.
- Required actual-duration integration and DST tests for 23-hour and 25-hour days.
- Removed fixed UTC−5 assumptions.

### Specification organization

- Added complete Feature 001 specification, plan, data model, checklist, and 27-task implementation list.
- Added bounded specifications and acceptance checklists for Features 002–004.
- Added future briefs for Features 005–010 without implementation tasks.
- Added product vision, roadmap, prototype definition of done, architecture guardrails, implementation sequence, backlog, open decisions, stakeholder guidance, and migration notes.
- Added a readable project JSON schema and example configuration.
