# Feature 002 Implementation Plan

## Scope

Feature 002 extends the accepted Feature 001 preparation core with deterministic feature recipes,
outlier-flag previews, ordered engineer-controlled filters, and four file artifacts. It remains a
headless core. It does not add modeling, model-residual filtering, Streamlit, arbitrary formulas, or
automatic search.

## Technical context

- Python 3.12, pandas, NumPy, Pydantic v2, and PyArrow already supplied by Feature 001;
- typed recipe models with `extra="forbid"` and schema version `0.1`;
- prepared input is the Feature 001 `prepared_data.parquet` regular-period table;
- deterministic JSON plus Parquet persistence;
- pytest, Ruff, and strict mypy remain the quality gate.

No new runtime dependency is required.

## Repository additions

```text
src/plant_energy_modeler/
├── recipes.py                    # Feature/flag/filter configuration contracts
├── features.py                   # Structured feature evaluation and flag previews
├── filters.py                    # Ordered mask evaluation and audit records
└── project.py                    # Incremental Feature 002 orchestration/persistence

tests/
├── test_feature_recipes.py
├── test_features.py
├── test_outlier_flags.py
├── test_filters.py
└── test_feature_pipeline_roundtrip.py
```

## Recipe contracts

### Feature recipe

`FeatureSetRecipe` records the schema version, project name, prepared Parquet path, prepared
frequency, and ordered definitions. Every definition stores:

- unique output name;
- operation;
- ordered source inputs;
- unit label;
- engineering rationale;
- explicit recipe order;
- operation-specific settings.

The six whitelisted operations are add, subtract, multiply, divide, fixed lag, and trailing rolling
mean. Binary operations have exactly two inputs. Lag and rolling operations have exactly one input.
Any unsupported or irrelevant operation setting is rejected.

Division has an explicit zero-denominator policy. P0 supports `missing_with_warning` as the safe
default and `error` as a deliberate strict alternative. A zero denominator is never converted to
infinity or zero.

Lag direction is fixed and named: the source value from an earlier prepared period is aligned to the
current result/target period. Positive period counts are required. Rolling definitions record window
length, minimum valid periods, and whether the current row is included.

Recipe order is the execution order. Dependencies on a derived feature must refer to an earlier
definition. Duplicate names, forward dependencies, cycles, output/source collisions, and missing
inputs are rejected with actionable errors.

### Flag and filter recipe

`FilterSetRecipe` contains ordered outlier flag definitions and ordered filter definitions.

IQR and standard-deviation flags record:

- unique output flag name and selected numeric column;
- method, multiplier, and tail;
- reference population (`all_nonmissing` or an inclusive-start/exclusive-end UTC date range);
- rationale and active state.

Reference statistics ignore missing selected-column values but never replace them with zero. The run
artifact freezes the calculated thresholds, reference counts, and exact flagged timestamps. An
inactive or active flag only creates a Boolean preview column; it never changes the included mask.

Filters support date range, require non-missing, minimum, maximum, production-stop threshold,
flagged-row exclusion, and manual timestamp exclusion. All definitions record a reason, order, and
active state. Flagged-row, production-stop, and manual exclusions have explicitly validated reasons;
all P0 filters require a nonblank reason for a uniformly auditable contract.

Minimum, maximum, and production-stop comparisons retain missing values. Missing rows are removed
only by an explicit require-non-missing rule. Date ranges use inclusive start and exclusive end.
Production-stop retains nonmissing values at or above its threshold. Manual timestamps are unique,
timezone-aware instants matched to `period_start_utc`.

## Period-safe lag and rolling alignment

The prepared frequency is saved in the feature recipe.

- Hourly lag/rolling uses a complete UTC hourly index. This preserves both repeated fall-back hours.
- Daily lag/rolling uses a complete plant-local naive day-boundary index from
  `period_start_local`. This preserves calendar-day alignment across 23-hour and 25-hour days.

The source table is reindexed to that declared period grid during a lag or rolling calculation.
Therefore a dropped/missing period becomes a missing position instead of silently allowing the next
available row to masquerade as the prior hour/day. `min_periods` still controls whether a rolling
result may be calculated when part of its calendar window is missing.

## Deterministic pipeline

```text
Feature 001 prepared_data.parquet
→ validate canonical period identity/order
→ execute ordered feature definitions
→ calculate outlier flag preview columns from declared reference populations
→ execute ordered active filters against one evolving included-row mask
→ build feature/filter audit records
→ save four artifacts
```

Filter predicates are frozen and engineer-controlled. With static predicates, reordering filters
does not change their final set intersection, but it does predictably change per-step before/after
counts and first-exclusion attribution. Both order and attribution are persisted visibly. No filter
threshold is optimized or recomputed to improve a future model.

## Artifacts

Feature 002 writes exactly:

- `feature_recipe.json` — replayable recipe, lineage, warnings, and feature execution summary;
- `filter_recipe.json` — replayable flags/filters, frozen thresholds, step audits, and affected
  timestamps;
- `prepared_features.parquet` — Feature 001 columns plus derived features and flag previews;
- `included_rows.parquet` — one row per prepared period containing `period_start_utc`, final
  `included`, `first_exclusion_filter`, and deterministic per-filter newly-excluded columns.

Files are staged and atomically replaced as one save operation. JSON is sorted, UTF-8, and rejects
NaN/Infinity. A saved recipe wrapper can be loaded directly; relative prepared-data paths resolve
from the recipe JSON directory.

## Test strategy

### Feature calculations

- hand-calculated add, subtract, multiply, and divide results;
- zero-denominator missing result plus warning, and strict-error alternative;
- missing propagation without zero substitution;
- one-period hourly and daily lag, including a missing calendar period;
- trailing rolling means with current row included and excluded;
- rolling window/minimum-period validation;
- derived-on-derived replay and lineage;
- duplicate, collision, unsupported, missing-input, forward, and cyclic dependency failures.

### Flags

- hand-calculated IQR fences and sample-standard-deviation bounds;
- lower, upper, and both-tail behavior;
- date-range reference population and exact reference counts;
- missing values are not flagged;
- flag previews leave every row initially included.

### Filters and audit

- all seven filter types;
- inclusive/exclusive date boundaries;
- missing values retained by threshold filters and removed only explicitly;
- exact before/after counts and newly affected timestamps;
- order-dependent attribution is visible and deterministic;
- disabled rule restores rows and retained recipe/audit entry;
- manual, flag, and stop reasons plus timezone-aware timestamp validation.

### Persistence and replay

- all four files exist with stable schemas;
- loading saved wrappers reproduces feature values, flag values, final mask, and audit data;
- malformed JSON/Parquet and noncanonical prepared input fail with actionable domain errors;
- no model/UI module or dependency appears.

## Main risks and mitigations

| Risk | Mitigation |
| --- | --- |
| lag bridges a removed period | construct a complete frequency-specific axis before shifting |
| DST changes daily UTC duration | use plant-local daily keys and UTC hourly keys |
| flag preview silently excludes rows | keep flag calculation before and separate from mask execution |
| missing values behave like zero | numeric operations propagate missing; threshold filters retain it |
| exclusion rationale is lost | nonblank reasons and exact timestamps in run audit |
| filter order is misunderstood | persist order, before/after counts, and first-exclusion attribution |
| unsafe formulas enter the core | closed operation enum; no parser, `eval`, imports, or callbacks |
| scope crosses into modeling/UI | no modeling dependencies, residual logic, Streamlit, or app code |

## Acceptance gate

Run:

```bash
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
```

Then complete `acceptance-checklist.md`, write `HANDOFF.md`, and stop before Feature 003.
