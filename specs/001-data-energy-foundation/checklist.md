# Feature 001 Acceptance Checklist

## Requirements

- [x] CSV, XLSX, and Parquet import work with the documented options.
- [x] Timestamp, target, and process columns are configurable.
- [x] Source and plant time zones are explicit.
- [x] Ambiguous and nonexistent local times follow the configured policy.
- [x] Interval-average, instantaneous-sample, and interval-energy target semantics are distinct, including timestamp role.
- [x] Hourly and daily outputs are supported.
- [x] Process aggregation is explicit by column.
- [x] Duplicate, gap, invalid-value, and incomplete-period reporting is visible.
- [x] Manifest and Parquet artifacts are written and reloadable.
- [x] A CLI runs a saved recipe.

## Numerical evidence

- [x] Normal-day constant-power result matches the hand calculation.
- [x] 23-hour DST day matches the hand calculation.
- [x] 25-hour DST day matches the hand calculation.
- [x] Irregular instantaneous samples match a hand-calculated trapezoidal result and reject gaps above the configured limit.
- [x] Interval splitting preserves total energy.
- [x] Equivalent CSV/XLSX/Parquet fixtures yield equivalent prepared values.
- [x] Coverage is bounded from 0 to 1 after overlap handling.

## Architecture and safety

- [x] No Streamlit or modeling dependency is present.
- [x] No fixed UTC−5 offset appears in code.
- [x] No default `MW × 24` shortcut appears in code.
- [x] Missing/invalid values are never silently changed to zero.
- [x] No real credentials or plant data are committed.
- [x] Project artifacts include `schema_version` and effective settings.

## Handoff

- [x] Test, lint, and type-check evidence is recorded.
- [x] Known limitations are documented.
- [x] Feature 001 is marked accepted.
- [x] Work stops before Feature 002.

Evidence and limitations are recorded in `HANDOFF.md` in this feature directory.
