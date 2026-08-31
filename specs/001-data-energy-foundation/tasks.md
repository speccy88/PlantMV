# Feature 001 Tasks

Complete tasks in order. Total: 27.

## A. Repository and contracts

- [x] **T001** Create the Python `src/` package, test directory, and minimal project metadata.
- [x] **T002** Add and lock only Feature 001 dependencies and configure Ruff plus static typing.
- [x] **T003** Implement Pydantic models for the Feature 001 data model.
- [x] **T004** Add schema-versioned example preparation configuration.
- [x] **T005** Create small non-sensitive CSV/XLSX/Parquet fixtures representing the same logical data.

## B. Ingestion

- [x] **T006** Implement CSV loading with explicit delimiter, encoding, decimal, and header options.
- [x] **T007** Implement XLSX worksheet loading.
- [x] **T008** Implement Parquet loading and common required-column validation.
- [x] **T009** Implement numeric parsing that records invalid values without converting them to zero.

## C. Time normalization

- [x] **T010** Implement timestamp parsing for aware and naive values.
- [x] **T011** Implement source localization with explicit ambiguous/nonexistent-time policies.
- [x] **T012** Implement canonical UTC conversion, sorting, and non-monotonic reporting.
- [x] **T013** Implement duplicate detection and explicit duplicate policies.
- [x] **T014** Implement plant-local hourly/day period boundaries with configurable day start.

## D. Energy intervals and aggregation

- [x] **T015** Implement unit conversion for MW/kW and MWh/kWh.
- [x] **T016** Implement start/end timestamp roles for interval-average power and rectangular integration.
- [x] **T017** Implement instantaneous-sample trapezoidal integration with a required maximum valid gap and no edge extrapolation.
- [x] **T018** Implement already-integrated interval-energy handling.
- [x] **T019** Implement interval splitting across hourly/daily boundaries while conserving energy.
- [x] **T020** Implement explicit process-column aggregations, including time-weighted mean.
- [x] **T021** Implement expected duration, union-based valid duration, coverage, and completeness flags.

## E. Quality and persistence

- [x] **T022** Implement the quality summary and actionable warnings/errors.
- [x] **T023** Implement deterministic JSON manifest serialization and Parquet output.
- [x] **T024** Implement source fingerprint metadata and application/library version capture.
- [x] **T025** Implement the `prepare` CLI and concise terminal summary.

## F. Verification and handoff

- [x] **T026** Add golden, DST, irregular-sampling, format-parity, property, and CLI round-trip tests specified by the plan.
- [x] **T027** Complete the acceptance checklist, update README examples, and write the Feature 001 handoff without planning Feature 002.

The XLSX and Parquet parity fixtures are generated from the committed sanitized CSV values in
temporary test directories. This keeps binary generated files out of source control while exercising
all three readers against the same logical table.
