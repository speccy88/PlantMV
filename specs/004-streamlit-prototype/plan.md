# Feature 004 Plan — Streamlit Prototype Workbench

**Status:** completed and accepted
**Milestone:** P0 working prototype
**Depends on:** accepted Features 001–003
**Stop gate:** no Feature 005 or later work

## Outcome

Deliver a French-first local Streamlit workbench that drives the existing deterministic core from
file import through one shared OLS/PLS comparison, persists inspectable project artifacts, reopens
saved work, compares named candidate runs without refitting, and exports discussion-ready HTML and
XLSX reports.

## Architecture

```text
app.py (Streamlit presentation and session state)
    -> plant_energy_modeler.workbench (local project/application operations)
    -> plant_energy_modeler.reporting (read-only result views and exports)
    -> accepted Feature 001–003 core
    -> project.json + JSONL + Parquet/JSON artifacts
```

The reusable package never imports Streamlit. `app.py` contains labels, widgets, layout, and chart
rendering only; it does not calculate energy, statistical metrics, coefficients, VIP, VIF, or
diagnostic thresholds.

## Persistence decision

The existing `project.json` contract remains the supported schema-v0.1 `PreparationRecipe`. This is
not replaced by a new whole-product schema during P0. A project directory contains:

```text
project.json
source/<uploaded-or-sample-file>
prepared/{prepared_data.parquet,quality_summary.json,preparation_manifest.json}
features/{feature_recipe.json,filter_recipe.json,prepared_features.parquet,included_rows.parquet}
runs/history.jsonl
runs/<candidate-id>/{model_run.json,*.parquet,report_inputs/{project.json,*.json,*.parquet}}
reports/
```

History is append-only and each candidate has its own artifact directory. Candidate-local report
inputs prevent later project-level recipe/filter edits from changing an earlier detailed view or
export. P0 can read a candidate directly from those saved files without refitting. Cryptographic
hashes, migrations, and a fully portable run bundle remain Feature 005 concerns.

## Implementation phases

### 1. Application boundary and sample workflow

- Add typed project paths, source preview/snapshot helpers, project save/open, and state discovery.
- Add deterministic sanitized daily sample generation spanning a DST transition.
- Add recipe constructors and project operations that call Features 001–003 without duplicating
  their calculations.
- Expose all P0 feature, outlier-preview, and filter recipe operations through typed inputs.

### 2. Candidate history and read-only comparison

- Persist each named paired OLS/PLS candidate in a unique directory.
- Append a compact typed summary to `runs/history.jsonl` only after all run artifacts exist.
- Load saved candidate artifacts and compare selected history entries without fitting again.
- Surface project/run identity, row counts, split, status labels, and method-specific context.

### 3. Reporting and exports

- Build presentation tables and chart-ready frames in a Streamlit-independent reporting module.
- Collect warnings for incomplete coverage, nonstandard term counts, reused validation,
  multicollinearity, and unresolved PLS Hydro-Québec methodology.
- Produce a UTF-8, self-contained HTML report with inline CSS/SVG and no external resources.
- Produce an XLSX workbook with configuration, filters/exclusions, comparison, OLS, PLS,
  predictions, residuals, rows, and latent PLS tables.

### 4. French-first Streamlit UI

- Add three explicit workspaces: Données et préparation, Modèles, Résultats et export.
- Keep advanced preparation settings collapsed while source semantics remain mandatory.
- Support upload and preview of CSV/XLSX/Parquet plus a one-click sanitized walkthrough.
- Provide structured feature/flag/filter builders, audit tables, included/excluded preview, and time
  series.
- Provide one shared paired-model form and named candidate save action.
- Render all required tables, warnings, help, and common/PLS charts from saved candidate artifacts.

### 5. Verification and handoff

- Add headless tests for project round-trip, append-only history, no-refit comparison, warnings,
  HTML, XLSX, and sanitized end-to-end execution.
- Add Streamlit AppTest coverage for the three workspaces and the sample workflow.
- Verify the package source does not import Streamlit.
- Update the walkthrough, README, known limitations, checklists, version, and Feature 004 handoff.
- Run the complete P0 suite, Ruff formatting/lint, and strict mypy; then stop.

## Risks and controls

| Risk | Control |
| --- | --- |
| UI duplicates numerical logic | all calculations and warning decisions live under `src/` |
| Streamlit reruns lose work | authoritative state is written to the selected project directory |
| candidate comparison silently refits | saved-manifest loader has no fitting call path |
| uploaded plant data enters git | generated project/data paths remain ignored |
| PLS appears formally accepted | exact unresolved-method label is displayed and exported |
| filters become metric optimization | only explicit engineer-entered recipes are supported |
| project schema is broken | retain schema-v0.1 preparation `project.json`; add no migration system |

## Verification commands

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
```
