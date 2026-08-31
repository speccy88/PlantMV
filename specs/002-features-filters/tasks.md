# Feature 002 Tasks

Complete tasks in order. Total: 28.

## A. Contracts and validation

- [x] **T201** Add typed enums and Pydantic contracts for all six feature operations.
- [x] **T202** Validate binary versus temporal operation fields, division policy, lag direction,
  rolling window, and minimum-period settings.
- [x] **T203** Validate feature name/order uniqueness, dependency order, cycles, and lineage.
- [x] **T204** Add typed IQR/standard-deviation flag contracts with explicit reference population,
  multiplier, tail, reason, order, and active state.
- [x] **T205** Add typed contracts for all seven ordered filter operations.
- [x] **T206** Validate active state, nonblank reasons, date ranges, thresholds, referenced flags, and
  timezone-aware unique manual timestamps.
- [x] **T207** Implement JSON loading of direct or saved-wrapper recipes with relative prepared-path
  resolution and actionable configuration errors.

## B. Structured feature execution

- [x] **T208** Validate the canonical Feature 001 prepared table and numeric operation inputs.
- [x] **T209** Implement add, subtract, multiply, and missing-propagating arithmetic.
- [x] **T210** Implement division with missing/warning or strict-error zero handling and no infinity.
- [x] **T211** Implement period-safe hourly/daily lag alignment with explicit earlier-source direction.
- [x] **T212** Implement period-safe trailing rolling mean with window, minimum periods, and current-row
  inclusion controls.
- [x] **T213** Build deterministic feature lineage, execution summaries, and structured warnings.

## C. Outlier previews

- [x] **T214** Implement declared all-nonmissing and UTC-date-range reference populations.
- [x] **T215** Implement IQR flag previews with lower/upper/both tails and frozen fence metadata.
- [x] **T216** Implement sample-standard-deviation flag previews with lower/upper/both tails and frozen
  bound metadata.
- [x] **T217** Preserve flags as Boolean preview columns without modifying the included mask.

## D. Ordered filters and audit

- [x] **T218** Implement date-range and require-non-missing filters.
- [x] **T219** Implement minimum, maximum, and production-stop filters while retaining missing values.
- [x] **T220** Implement explicit flagged-row exclusion and exact manual timestamp exclusion.
- [x] **T221** Implement ordered reversible mask execution with disabled-rule audit entries.
- [x] **T222** Record before/after counts, newly affected timestamps, reference population, and
  first-exclusion attribution for every filter.
- [x] **T223** Build the final included-row mask table with deterministic per-filter audit columns.

## E. Orchestration and persistence

- [x] **T224** Implement Feature 002 orchestration from Feature 001 Parquet through features, flags,
  filters, and audit artifacts.
- [x] **T225** Implement staged deterministic persistence of the four required Feature 002 artifacts.
- [x] **T226** Implement saved-recipe replay and exact feature/mask reproduction.

## F. Verification and handoff

- [x] **T227** Add calculation, validation, flag, filter, ordering, reversibility, persistence, and replay
  tests covering every acceptance scenario.
- [x] **T228** Update user/developer documentation, complete the acceptance checklist, write the Feature
  002 handoff, run pytest/Ruff/mypy, and stop before Feature 003.
