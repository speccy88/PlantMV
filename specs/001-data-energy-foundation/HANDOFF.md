# Feature 001 Handoff — Data and Energy Foundation

**Status:** accepted
**Accepted:** 2026-08-31
**Scope boundary:** Feature 001 only; no Feature 002 formulas, filters, or modeling code exists.

## Delivered outcome

The repository now contains a headless Python package and CLI that can load CSV, XLSX, or Parquet,
normalize source timestamps to canonical UTC, interpret three explicit target semantics, and produce
hourly or plant-local daily MWh tables. The saved result consists of exactly:

- `prepared_data.parquet`;
- `quality_summary.json`;
- `preparation_manifest.json`.

The manifest contains the complete effective recipe, source size/mtime/SHA-256, target semantics,
integration method, row and duration summaries, canonical output columns, and library versions. A
manifest can be passed back to the CLI as the saved recipe when its source is unchanged.

## Numerical evidence

- 4 MW across four 15-minute intervals: 4 MWh.
- 10 MW across a normal Toronto day: 240 MWh.
- 10 MW across the 23-hour spring DST day: 230 MWh.
- 10 MW across the 25-hour fall DST day: 250 MWh.
- A 12 MW interval from 00:50–01:20 splits into 2 MWh and 4 MWh.
- A linear ramp from 0 to 4 MW over 00:30–01:30 splits into 0.5 MWh and 1.5 MWh.
- Overlapping coverage uses the interval union and remains bounded from 0 to 1.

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
45 passed
58 files already formatted
All checks passed!
Success: no issues found in 10 source files
```

The CLI example also completed with 4 MWh and wrote all three artifacts:

```bash
uv run python -m plant_energy_modeler.cli prepare \
  --config examples/preparation.example.json \
  --output projects/example/prepared
```

## Known limitations retained honestly

- For interval-end timestamps without an explicit start column, the first boundary is either excluded
  or derived from the explicitly configured nominal duration. The schema's historical
  `last_interval_policy` name also controls that first interval.
- Interval-energy values that cross a period boundary are allocated uniformly over their declared
  duration. This assumption is recorded as `interval_energy_uniform_allocation`.
- Valid-duration coverage uses the union of overlaps. If source intervals overlap, their declared
  energy is still summed and a prominent quality warning is emitted; the program does not guess which
  source interval is authoritative.
- Process values are treated as interval-like values attached to the target row. A separate process
  timestamp/value semantic model is not part of Feature 001.
- Duplicate aggregation supports an explicitly selected mean, sum, minimum, or maximum. More
  specialized engineering aggregation is deferred until a concrete source requires it.
- The SHA-256 source fingerprint is always calculated in Feature 001; an opt-out is not exposed.
- Weekly/monthly output, imputation, feature formulas, business filters, modeling, PI access, and a GUI
  remain outside this feature.

## Gate

Feature 001 is accepted. Development stops here pending authorization for the next numbered feature.
