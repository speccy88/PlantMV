# Feature 001 Implementation Plan

## Technical context

Feature 001 is a headless Python data-preparation package and CLI.

Recommended initial stack:

- Python 3.12;
- `uv` for environment and lock management;
- pandas and NumPy;
- Pydantic v2;
- PyArrow for Parquet;
- openpyxl for XLSX;
- Typer or argparse for the small CLI;
- pytest and Hypothesis;
- Ruff and mypy/pyright.

No Streamlit or modeling libraries are required yet.

## Repository additions

```text
src/plant_energy_modeler/
├── __init__.py
├── config.py
├── ingestion.py
├── timebase.py
├── energy.py
├── aggregation.py
├── quality.py
├── project.py
└── cli.py

tests/
├── fixtures/
├── test_ingestion.py
├── test_timebase.py
├── test_energy_interval_average.py
├── test_energy_instantaneous.py
├── test_aggregation.py
├── test_quality.py
└── test_cli_roundtrip.py
```

Create modules only when the task that needs them begins.

## Processing design

### 1. Load without changing meaning

The loader reads source values, records raw row counts, and does not fill missing values or replace invalid values with zero.

### 2. Normalize timestamps

- Parse source timestamps.
- Localize naive timestamps only with configured policies.
- Convert to canonical UTC.
- Sort chronologically while reporting the original non-monotonic count.
- Apply the explicit duplicate policy.

### 3. Build target intervals

#### Interval-average power

Use the declared timestamp role. For `interval_start`, an explicit end, next timestamp, or configured nominal duration may define the interval. For `interval_end`, use an explicit start, previous timestamp, or configured nominal duration. Edge intervals are excluded unless their boundary is explicitly knowable.

Energy is rectangular integration over each valid interval.

#### Instantaneous samples

Use adjacent sample pairs and trapezoidal integration. This assumes linear variation between the two samples. A maximum valid gap is required; pairs exceeding it are excluded from valid energy and reported. Do not extrapolate before the first point or after the last point.

#### Interval energy

Convert kWh to MWh if required, use the declared start/end timestamp role or explicit boundaries, and sum without multiplying by duration.

### 4. Split intervals across output boundaries

An interval that crosses an hour or plant-day boundary must be apportioned by actual overlapping duration rather than assigned wholly to one row.

This rule is essential for irregular samples and DST-safe daily totals.

### 5. Aggregate process variables

For interval-like process values, time-weighted means use overlap duration. Ordinary mean/sum/min/max/first/last remain explicit alternatives.

### 6. Calculate expected duration and coverage

Expected duration comes from consecutive plant-local period boundaries converted to UTC. This naturally yields 23, 24, or 25 hours on DST transitions.

Coverage should be based on the union of valid target interval overlaps to avoid double counting duplicate/overlapping intervals.

### 7. Save artifacts

Write:

- `prepared_data.parquet`;
- `quality_summary.json`;
- `preparation_manifest.json`.

Use stable JSON serialization for deterministic comparison.

## CLI

Target usage:

```bash
python -m plant_energy_modeler.cli prepare \
  --config examples/preparation.example.json \
  --output projects/example/prepared
```

The CLI prints a concise summary and exits nonzero for invalid configuration or unrecoverable data errors.

## Test strategy

### Golden examples

- 4 MW average for four 15-minute intervals = 4 MWh over one hour.
- 10 MW constant across a full normal local day = 240 MWh.
- 10 MW constant across spring DST day = 230 MWh.
- 10 MW constant across fall DST day = 250 MWh.
- irregular point samples with a hand-calculated trapezoidal result.

### File-format parity

The same logical fixture stored as CSV, XLSX, and Parquet should produce equivalent prepared values.

### Property tests

Useful bounded properties:

- constant nonnegative power integrates to power × covered duration;
- splitting an interval across period boundaries preserves total energy;
- UTC round-trip preserves ordering;
- coverage never exceeds 1 after duplicate/overlap handling.

## Error handling

Use domain-specific exceptions with concise messages for:

- missing columns;
- invalid time zone;
- ambiguous/nonexistent local time under `raise`;
- unsupported units;
- incompatible target semantics;
- impossible interval boundaries;
- output write failures.

## Constitution gates

Before acceptance:

- no GUI dependency exists;
- no fixed UTC offset exists;
- no silent 24-hour assumption exists;
- no missing-to-zero conversion exists;
- integration and DST golden tests pass;
- artifacts include schema version and effective settings.

## Main risks

| Risk | Mitigation |
| --- | --- |
| PI exports have unclear value semantics | require explicit quantity kind and record it |
| last interval is unknowable | explicit last-interval policy; default exclude |
| DST localization ambiguity | configured policies and golden tests |
| overlapping intervals inflate coverage | union-based coverage calculation |
| Excel parsing differences | file-format parity fixture |
| implementation grows into later features | enforce Feature 001 non-goals and agent stop rules |
