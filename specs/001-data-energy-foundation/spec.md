---
sequence: 001
milestone: P0-working-prototype
status: accepted
accepted: 2026-08-31
required_for_prototype: true
depends_on: []
quality_target: prototype-safe
---

# Feature 001 — Data and Energy Foundation

## Objective

Create a headless, tested data-preparation foundation that imports common file formats, normalizes timestamps, interprets power/energy semantics explicitly, and produces trustworthy hourly or daily modeling tables.

This feature intentionally contains no modeling GUI, feature formulas, business filters, OLS, PLS, PCA, PI Web API, CUSUM, or FSU workflow.

## Primary user outcome

Fred can prepare a real mill dataset without editing the preparation code and can verify how `JIW-TOT-9000` was converted from MW to MWh.

## User stories

### US1 — Import a source table

As an engineer, I can load CSV, XLSX, or Parquet and select the relevant sheet and columns so that the program can work with my exported process data.

**Acceptance scenarios**

1. A CSV with timestamps and numeric columns is loaded with an explicit delimiter and decimal convention.
2. An XLSX workbook allows selection of one worksheet.
3. A Parquet file preserves timestamp and numeric types where possible.
4. Missing required columns produce a clear error naming the column.

### US2 — Configure time correctly

As an engineer, I can declare the source time zone, plant time zone, and plant-day boundary so that data is aligned to the actual operating calendar.

**Acceptance scenarios**

1. UTC timestamps convert to `America/Toronto` correctly.
2. Naive local timestamps require an explicit ambiguity/nonexistent-time policy.
3. Fall-back duplicate local clock times are not silently collapsed.
4. A non-midnight day boundary can be represented, even though `00:00` is the default.

### US3 — Declare target semantics

As an engineer, I can state whether my target values are interval-average power, instantaneous power samples, or interval energy so that the application uses the correct integration method.

**Acceptance scenarios**

1. Interval-average MW is multiplied by its actual interval duration.
2. The user declares whether an interval timestamp marks its start or end.
3. Instantaneous MW samples are integrated trapezoidally only across gaps within the configured maximum valid gap.
4. Interval MWh is summed without another power conversion.
5. The chosen method and timestamp role are written to the preparation manifest.

### US4 — Produce hourly or daily MWh

As an engineer, I can aggregate to hourly or daily periods and see energy and process summaries aligned to the same periods.

**Acceptance scenarios**

1. A complete 24-hour day integrates to the known expected MWh.
2. A spring DST day uses 23 expected hours.
3. A fall DST day uses 25 expected hours.
4. An incomplete period remains visible with coverage information rather than being silently scaled to a full period.

### US5 — Inspect data quality and save the result

As an engineer, I can see duplicates, invalid values, gaps, coverage, and incomplete periods, then save the prepared table and its recipe.

**Acceptance scenarios**

1. Duplicate timestamps are counted and handled by an explicit policy.
2. Missing target coverage is reported by period.
3. Invalid numeric values are identified.
4. Prepared data is saved to Parquet with a versioned JSON manifest.
5. Reloading the same manifest and unchanged source reproduces the same prepared values.

## Functional requirements

### Import

- **FR-001** Support CSV, XLSX, and Parquet.
- **FR-002** Allow CSV delimiter, encoding, decimal mark, and header-row configuration.
- **FR-003** Allow XLSX worksheet selection.
- **FR-004** Select one timestamp column, one target column, and zero or more process columns.
- **FR-005** Never silently coerce unparseable target values to zero.

### Time

- **FR-006** Support aware timestamps and naive timestamps with explicit source-zone policy.
- **FR-007** Convert to an IANA plant time zone; default `America/Toronto`.
- **FR-008** Support explicit ambiguous and nonexistent local-time policies.
- **FR-009** Support a configurable local plant-day start; default `00:00`.
- **FR-010** Preserve a canonical UTC timestamp internally while retaining plant-local period labels.

### Target semantics and integration

- **FR-011** Target quantity kind is one of `interval_average_power`, `instantaneous_power`, or `interval_energy`, with an explicit timestamp role of sample time, interval start, or interval end.
- **FR-012** Supported initial power unit is MW and supported initial energy unit is MWh; explicit conversion may also accept kW/kWh.
- **FR-013** Interval-average power integration uses actual interval duration and the declared timestamp role.
- **FR-014** Instantaneous-sample integration uses trapezoids only within a configured maximum valid gap and does not extrapolate over unknown edge intervals.
- **FR-015** Already-integrated energy is not multiplied by duration and is assigned to declared interval boundaries.
- **FR-016** The first/last interval behavior is explicit; no silent nominal-duration assumption.

### Aggregation

- **FR-017** Support `hourly` and `daily` output frequencies.
- **FR-018** Aggregate process columns with an explicit operation per column from: time-weighted mean, mean, sum, minimum, maximum, first, or last.
- **FR-019** Produce period start, period end, target MWh, valid duration, expected duration, coverage fraction, source-row count, and completeness flag.
- **FR-020** Do not automatically impute missing process or target values.

### Quality and persistence

- **FR-021** Report unparseable timestamps, duplicate timestamps, invalid numerics, non-monotonic rows, gaps, and incomplete periods.
- **FR-022** Duplicate handling is selected from `error`, `keep_first`, `keep_last`, or an explicitly configured aggregation.
- **FR-023** Completeness threshold is configurable and recorded; periods below it are flagged rather than silently dropped.
- **FR-024** Save `prepared_data.parquet`, `quality_summary.json`, and `preparation_manifest.json`.
- **FR-025** Include `schema_version`, source fingerprint metadata, library version metadata, and every effective preparation setting.
- **FR-026** Provide a small CLI for running a saved preparation recipe.

## Non-functional requirements

- **NFR-001** Core code has no GUI dependency.
- **NFR-002** Errors are actionable and identify the relevant file, column, timestamp, or setting.
- **NFR-003** Calculations are deterministic for the same source and manifest.
- **NFR-004** Unit and DST tests run without network access.
- **NFR-005** Real plant data and credentials are not included in the repository.

## Non-goals

- feature formulas and lags;
- business or production-stop filtering;
- model fitting;
- Streamlit;
- PI Web API;
- weekly/monthly aggregation;
- automatic missing-data imputation;
- automatic outlier removal;
- full dimensional-analysis engine.

## Success criteria

- A known 15-minute interval-average MW fixture integrates to the exact expected MWh.
- UTC-to-plant conversion and both DST transition-day fixtures pass.
- An irregular instantaneous-power fixture matches an independently calculated trapezoidal result.
- The output manifest explains every time, integration, aggregation, and coverage decision.
- A CLI round-trip reproduces the prepared Parquet table.
