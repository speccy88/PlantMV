---
sequence: 004
milestone: P0-working-prototype
status: accepted
depends_on: [001, 002, 003]
required_for_prototype: true
quality_target: usable-prototype
---

# Feature 004 — Streamlit Prototype Workbench

## Objective

Expose the completed data, feature/filter, and OLS/PLS core through a small local interface that Fred can use for real model discovery.

## Workspace 1 — Data and preparation

The user can:

- create/open a project;
- import CSV, XLSX, or Parquet;
- map timestamps, target, and process columns;
- declare target semantics and units;
- configure time zone, day boundary, output frequency, and coverage;
- inspect data-quality summaries;
- create Feature 002 recipes and filters;
- preview included/excluded rows and time series.

## Workspace 2 — Models

The user can:

- select Y and up to five model terms by default;
- select train and validation dates;
- fit OLS;
- fit PLS with a chosen component count;
- fit both on one shared dataset;
- save a named candidate run.

## Workspace 3 — Results and export

The user can view:

- the shared OLS/PLS comparison table;
- OLS coefficients, t, p, confidence intervals, VIF, R², adjusted R², CV(RMSE), and DW;
- PLS coefficients, VIP, component count, basic scores/loadings tables and plots, R², CV(RMSE), and DW;
- actual versus predicted over time;
- predicted versus actual scatter;
- residuals over time;
- correlation matrix;
- PLS VIP bars, loading-by-component bars, and a basic score plot when at least two components exist;
- row counts and excluded-row summary;
- clear status labels from the statistical contract.

## Functional requirements

- **FR-401** Use Streamlit as a thin UI; no statistical formula is implemented in page code.
- **FR-402** Provide the three workspaces above with a clear left-to-right or top-to-bottom workflow.
- **FR-403** Keep the current effective configuration visible and saveable.
- **FR-404** Save/open a project using versioned JSON and Parquet artifacts.
- **FR-405** Keep a simple append-only run list with run name, method, timestamp, variable list, split, and key metrics.
- **FR-406** Allow comparison of saved candidates without refitting when artifacts are unchanged.
- **FR-407** Export one self-contained HTML summary and one XLSX workbook containing configuration, filters, comparison, coefficients/VIP, predictions, and residuals.
- **FR-408** Surface warnings for incomplete coverage, >5 terms, validation reuse, high OLS multicollinearity, and unresolved PLS Hydro-Québec methodology.
- **FR-409** Provide concise French-first help text for MW versus MWh, lag direction, VIF, VIP, and validation.
- **FR-410** Provide one documented end-to-end walkthrough using sanitized/sample data.

## Usability constraints

- The normal workflow should require no Python editing.
- Advanced settings should not dominate the first screen.
- Every chart should link clearly to the selected project/run.
- Errors should preserve user inputs and explain the next action.
- Long-running work should show progress; P0 does not require a background job system.

## Non-goals

- direct PI Web API;
- authentication or multi-user support;
- automated candidate/model/filter search;
- interactive PCA/PLS brushing;
- formal frozen baselines, CUSUM, or FSU;
- a database;
- installer, code signing, or product telemetry;
- PySide6.

## Acceptance scenarios

1. A new user follows the walkthrough from file import to OLS/PLS comparison without editing code.
2. Closing and reopening the app preserves the project through saved files.
3. Refitting unchanged configuration reproduces the same results.
4. OLS and PLS warnings/status labels match the statistical contract.
5. HTML and XLSX exports contain enough information to reproduce and discuss the run.
6. A strong-VIF OLS run suggests comparing PLS without declaring PLS automatically superior.
7. The full P0 definition of done passes.

## Completion gate

When this feature and `docs/PROTOTYPE_DEFINITION_OF_DONE.md` pass:

- tag the application `0.1.0`;
- write a prototype handoff and known-limitations note;
- stop development;
- use the tool on real M&V model discovery;
- do not implement Feature 005 or later without explicit authorization.
