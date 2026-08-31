# Feature 004 / P0 Handoff — Streamlit Prototype Workbench

**Status:** accepted
**Application version:** 0.1.0
**Accepted:** 2026-08-31
**Scope boundary:** Feature 004 and the P0 milestone only; Feature 005 was not implemented or
scaffolded.

## Delivered outcome

PlantMV is now a usable French-first local workbench around the accepted Feature 001–003 core.
`app.py` is the sole Streamlit presentation entry point. Reusable orchestration lives in
`plant_energy_modeler.workbench`, and all saved-result views and exports live in
`plant_energy_modeler.reporting`; no package module imports Streamlit.

The three workspaces provide:

- CSV/XLSX/Parquet import, preview, worksheet selection, source mapping, explicit target/time/energy
  semantics, quality policies, daily/hourly preparation, and quality evidence;
- structured Feature 002 variables, IQR/sample-SD flag previews, every P0 filter operation,
  before/after audits, and a persistent included-row mask;
- one shared chronological OLS/PLS fit with the default five-term boundary, explicit nonstandard
  override, PLS component count, validation-reuse disclosure, and named candidate save;
- the complete common, OLS-specific, and PLS-specific tables and charts required by the P0 DoD;
- exact honest status labels, including `PLS candidate — Hydro-Québec method review required`;
- self-contained HTML and multi-sheet XLSX downloads.

## Project and run persistence

The existing schema-v0.1 `PreparationRecipe` remains `project.json`; no breaking project-schema
change or migration system was introduced. Feature 001’s three files, Feature 002’s four files, and
Feature 003’s seven files remain intact.

Each named candidate is written to a unique `runs/<candidate-id>/` directory before two method-level
records are appended together to `runs/history.jsonl`. Earlier history bytes and candidate folders
are never overwritten. Each candidate also stores a candidate-local `report_inputs/` snapshot, so
later preparation, feature, or filter changes cannot rewrite an earlier detailed view, correlation,
HTML, or XLSX export. Candidate comparison and detailed result views load saved JSON/Parquet
evidence directly and do not call the fitting or replay path. Cryptographic hashes and migrations
remain correctly deferred to Feature 005.

## Sanitized end-to-end evidence

The one-click sample creates synthetic hourly process values from January through April 2026 and
aggregates 109 Toronto-local days, including the 23-hour spring DST day. It adds an interaction and a
positive lag, previews an IQR flag, and activates date, nonmissing, minimum, maximum,
production-stop, reviewed-flag, and reasoned manual filters. It retains 102 rows before model
complete-case/split selection.

The saved three-term paired candidate produced strong but deliberately synthetic evidence:

- OLS training prediction R² approximately 0.991;
- OLS chronological-validation R² approximately 0.997;
- PLS training prediction R² approximately 0.989;
- PLS chronological-validation R² approximately 0.971.

The sample intentionally produces a multicollinearity warning so the UI demonstrates the bounded
recommendation to compare PLS without declaring it automatically superior.

## Verification evidence

Run from the repository root:

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
```

Result at acceptance:

```text
197 passed
95 files already formatted
All checks passed!
Success: no issues found in 20 source files
```

The 23 Feature 004 tests cover all three source formats, safe upload snapshotting, the full sanitized
pipeline, the 23-hour sample day, all seven filters, persisted outlier review, target-leakage
rejection, schema-v0.1 reopen, exact replay tolerance, append-only history with split details,
candidate-local immutable report inputs, no-refit saved comparison, complete HTML/XLSX evidence,
absence of workbook formulas, core/UI dependency direction, upload through Streamlit AppTest, full
nondefault-setting and XLSX-sheet hydration, A→B project isolation, the real fit-button navigation
path, malformed-project and corrupt-candidate recovery, all three workspaces, downloads, and a
fresh-session project reopen.

## Known limitations

The full user-facing list is in `docs/PROTOTYPE_KNOWN_LIMITATIONS.md` and is repeated in the app and
reports. The important boundaries are unresolved formal PLS acceptance and composite counting, one
chronological split, static engineer-controlled filters, advisory VIF/DW interpretation, unit labels
without dimensional proof, path-based P0 artifacts without Feature 005 freezing, and no PI, PCA,
savings, FSU/CUSUM, database, authentication, or installer.

## Gate

Feature 004 and the complete P0 Definition of Done are accepted. Apply the literal Git tag `0.1.0`
to the release commit, then stop development and use the prototype on real M&V model discovery.
Do not begin Feature 005 or any later feature without explicit authorization based on actual use.
