# Feature 001 Data Model

The Feature 001 model is deliberately small. Pydantic classes may use different internal names, but the saved representation must preserve these concepts.

## DataSourceConfig

| Field | Type | Notes |
| --- | --- | --- |
| `path` | string | local file path; may be relative to project |
| `format` | enum | `csv`, `xlsx`, `parquet` |
| `sheet` | string/null | XLSX only |
| `csv_options` | object/null | delimiter, encoding, decimal mark, header row |
| `timestamp_column` | string | required |
| `target_column` | string | required |
| `process_columns` | list[string] | may be empty in Feature 001 tests |

## TimeConfig

| Field | Type | Notes |
| --- | --- | --- |
| `source_timezone` | IANA name/null | required for naive timestamps |
| `plant_timezone` | IANA name | default `America/Toronto` |
| `ambiguous_time_policy` | enum | `raise`, `infer`, `first`, `second`, `nat` |
| `nonexistent_time_policy` | enum | `raise`, `shift_forward`, `shift_backward`, `nat` |
| `plant_day_start` | local time | default `00:00` |

## TargetConfig

| Field | Type | Notes |
| --- | --- | --- |
| `quantity_kind` | enum | interval-average power, instantaneous power, interval energy |
| `timestamp_role` | enum | `sample_time`, `interval_start`, `interval_end` |
| `source_unit` | enum | initial: MW, kW, MWh, kWh |
| `interval_end_column` | string/null | optional explicit interval end |
| `nominal_interval_minutes` | number/null | never used silently |
| `last_interval_policy` | enum | `exclude`, `use_explicit_end`, `use_nominal_if_configured` |

## ProcessAggregation

| Field | Type | Notes |
| --- | --- | --- |
| `column` | string | source process column |
| `operation` | enum | time-weighted mean, mean, sum, min, max, first, last |
| `unit_label` | string/null | display metadata only in P0 |

## AggregationConfig

| Field | Type | Notes |
| --- | --- | --- |
| `frequency` | enum | `hourly`, `daily` |
| `process_aggregations` | list[ProcessAggregation] | explicit per column |
| `completeness_threshold` | number | 0–1, recorded and configurable |

## QualityPolicy

| Field | Type | Notes |
| --- | --- | --- |
| `duplicate_policy` | enum | error, keep first, keep last, explicit aggregate |
| `negative_energy_policy` | enum | flag or error; never silently correct |
| `maximum_gap_minutes` | number/null | required for instantaneous samples; larger gaps are excluded from valid integration and flagged |
| `drop_incomplete_periods` | boolean | default false; if true it is explicit in manifest |

## PreparationRecipe

Contains:

- `schema_version`;
- project name;
- `DataSourceConfig`;
- `TimeConfig`;
- `TargetConfig`;
- `AggregationConfig`;
- `QualityPolicy`;
- creation timestamp and application version.

## PreparedDatasetManifest

Contains:

- recipe identity;
- source file size, modified time, and SHA-256 when enabled;
- row counts before and after parsing;
- canonical column names;
- output file path and row count;
- target semantics and units;
- UTC and local time ranges;
- integration method;
- expected/valid duration summaries;
- incomplete-period count;
- warnings;
- library versions.

## Prepared table columns

Required columns:

- `period_start_utc`;
- `period_end_utc`;
- `period_start_local`;
- `target_energy_mwh`;
- `valid_duration_hours`;
- `expected_duration_hours`;
- `coverage_fraction`;
- `source_row_count`;
- `is_complete`;
- aggregated process columns.

## QualitySummary

At minimum:

- source rows;
- parsed rows;
- invalid timestamp rows;
- invalid target rows;
- duplicate timestamp count;
- gap count and largest gap;
- negative target/energy count;
- output periods;
- incomplete periods;
- coverage distribution;
- warnings and applied policies.
