# Feature 004 Tasks — Streamlit Prototype Workbench

## A. Plan and contracts

- [x] T401 Reconcile Feature 004 with the constitution, full P0 DoD, accepted handoffs, and
  statistical contract.
- [x] T402 Record the thin-UI dependency direction and schema-compatible persistence decision.
- [x] T403 Add Streamlit and test/runtime dependencies without adding future infrastructure.

## B. UI-independent workbench application layer

- [x] T404 Add typed project paths and actionable project-directory validation.
- [x] T405 Add CSV/XLSX/Parquet source preview with XLSX sheet discovery.
- [x] T406 Add safe uploaded-source snapshotting and versioned `project.json` save/open.
- [x] T407 Add project-state discovery for preparation, feature/filter, and candidate artifacts.
- [x] T408 Add typed builders for preparation, features, outlier flags, and all seven P0 filters.
- [x] T409 Add deterministic calls into the Feature 001 and Feature 002 pipelines.
- [x] T410 Add a deterministic sanitized dataset and complete sample recipe workflow.

## C. Candidate execution and history

- [x] T411 Add typed candidate history entries with run name, method, timestamp, variables, split,
  and key metrics.
- [x] T412 Save each paired run to a unique candidate directory before appending history.
- [x] T413 Validate and read append-only JSONL history with actionable corruption errors.
- [x] T414 Load saved candidate JSON/Parquet artifacts without refitting.
- [x] T415 Compare selected saved candidates from their persisted key metrics.

## D. Reporting and export

- [x] T416 Build comparison, OLS coefficient/VIF/check, PLS coefficient/VIP, split, exclusion,
  correlation, prediction, residual, score, and loading views.
- [x] T417 Centralize warnings for coverage, >5 terms, validation reuse, high/infinite VIF, and PLS
  methodology.
- [x] T418 Generate a readable self-contained HTML report with inline CSS/SVG.
- [x] T419 Generate an XLSX workbook containing configuration, filters/exclusions, results,
  predictions/residuals, rows, and PLS artifacts.

## E. French-first Streamlit presentation

- [x] T420 Add a documented local `streamlit run app.py` entry point.
- [x] T421 Add the three required workspaces and persistent project selector.
- [x] T422 Add upload/sample, source mapping, semantics, time, quality, and preparation controls.
- [x] T423 Add structured feature, outlier-preview, and filter builders for every P0 operation.
- [x] T424 Display effective configuration, quality, per-filter counts, mask preview, and time series.
- [x] T425 Add paired OLS/PLS model selection, chronological split, components, and named save.
- [x] T426 Display saved-candidate comparison and all required result tables/status labels.
- [x] T427 Display actual/predicted, scatter, residual, correlation, VIP, loading, and score charts.
- [x] T428 Add French help for MW/MWh, lag direction, VIF, VIP, and chronological validation.
- [x] T429 Add HTML/XLSX download actions based on saved artifacts.

## F. Tests and documentation

- [x] T430 Test project JSON/Parquet save/open and unchanged-result reproduction.
- [x] T431 Test append-only history and saved comparison without refitting.
- [x] T432 Test warning provenance and exact PLS status language.
- [x] T433 Test HTML self-containment/content and required XLSX sheets/content.
- [x] T434 Test the sanitized file-to-comparison workflow end to end.
- [x] T435 Add Streamlit AppTest coverage for all workspaces and the sample workflow.
- [x] T436 Assert the reusable package does not import Streamlit.
- [x] T437 Document the sanitized walkthrough and visible prototype limitations.
- [x] T438 Update README/status and mark application version `0.1.0`.
- [x] T439 Complete the Feature 004 checklist and every full P0 DoD item with evidence.
- [x] T440 Run full pytest, Ruff format/lint, and strict mypy.
- [x] T441 Write the Feature 004/P0 handoff and stop before Feature 005.
- [x] T442 Freeze candidate-local reporting inputs and prove later recipes cannot alter old exports.
- [x] T443 Hydrate all saved preparation/model controls and isolate state across project switches.
- [x] T444 Add safe post-fit navigation, corrupt-artifact recovery, and a real fit-button AppTest.
- [x] T445 Gate flagged-row exclusion on persisted review and block target-derived model terms.
- [x] T446 Export complete HTML tables plus PLS scaling, dataset, validation, and project identity.
