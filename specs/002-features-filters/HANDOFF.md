# Feature 002 Handoff — Features and Filtering

**Status:** accepted
**Accepted:** 2026-08-31
**Scope boundary:** Feature 002 only; no OLS, PLS, PCA, Streamlit, residual filtering, or automatic
search was added.

## Delivered outcome

Feature 002 consumes the accepted Feature 001 `prepared_data.parquet` table and provides a typed,
headless, deterministic preparation layer for candidate model columns and included rows.

Delivered structured features:

- add;
- subtract;
- multiply/interaction;
- divide/ratio with `missing_with_warning` or deliberate strict-error zero handling;
- fixed positive lag with the explicit meaning “earlier source period aligned to the current
  result/target period”;
- trailing rolling mean with saved window, minimum valid periods, and current-row inclusion.

Every feature records its name, operation, inputs, unit label, rationale, order, direct settings, raw
source lineage, output missing count, and temporal direction where relevant. Duplicate names,
collisions, missing/nonnumeric inputs, invalid settings, forward dependencies, and cycles fail
actionably. There is no formula parser, `eval`, or `exec` path.

Delivered outlier previews:

- IQR with linear-interpolation quartiles;
- sample standard deviation with `ddof=1`;
- lower, upper, or both tails;
- all-nonmissing or explicit half-open UTC date-range reference populations;
- frozen thresholds, counts, comparison semantics, and exact flagged timestamps in the JSON audit.

Flags are Boolean preview columns. They do not alter the mask. An explicit active
`exclude_flagged` filter with a reason is required to remove them.

Delivered ordered filters:

- half-open UTC date range;
- require non-missing;
- minimum;
- maximum;
- production-stop minimum;
- explicitly selected outlier flag;
- exact manual UTC timestamp exclusion.

Every filter retains its reason and active state. Each replay starts with an all-true mask, so
disabling a filter restores rows except where another active rule excludes the same row. Audits store
the incoming reference population, condition matches, before/after counts, newly affected exact
timestamps, and first-exclusion attribution. Minimum, maximum, and stop rules retain missing values;
only `require_nonmissing` removes missing rows.

## DST, gaps, and ordering semantics

Hourly temporal features use a complete UTC hourly axis. Daily temporal features use a complete
plant-local naive daily-boundary axis. A missing prepared period becomes a missing calendar slot, so
lag/rolling calculations do not silently treat the next retained row as adjacent. Daily lags remain
aligned to the prior local day across 23-hour and 25-hour days.

Filters are static engineer-selected predicates. Their final included set is therefore the
intersection of active rules. Reordering overlapping rules changes the visible before/after counts
and first-exclusion attribution, not the mathematical final intersection. This behavior is explicit
and tested; no threshold is adapted to improve a future model.

## Persistence and replay

Feature 002 stages and writes exactly four files:

- `feature_recipe.json`;
- `filter_recipe.json`;
- `prepared_features.parquet`;
- `included_rows.parquet`.

The feature Parquet retains all Feature 001 rows and columns plus derived features and preview flags.
The included-row Parquet retains one row per canonical UTC period, the final Boolean mask,
first-exclusion name, and one deterministic newly-excluded column per filter. Saved JSON wrappers can
be loaded directly; relative prepared-data paths resolve from the recipe location. Replay against the
same Feature 001 table reproduces feature values, flags, mask, thresholds, and audit records exactly.

## Verification evidence

Run from the repository root:

```bash
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
```

Result at acceptance:

```text
87 passed
70 files already formatted
All checks passed!
Success: no issues found in 13 source files
```

The suite includes all prior Feature 001 tests plus hand-calculated arithmetic, zero-denominator,
DST/gap lag, rolling, lineage, recipe validation, IQR/sample-SD, all seven filters, order attribution,
toggle reversibility, exact manual timestamps, four-artifact persistence, and byte-stable replay
tests. An AST test also confirms there is no dynamic `eval` or `exec` call in the package.

## Known limitations retained honestly

- Feature 002 is a headless core. The no-code interactive workflow arrives in Feature 004.
- Unit labels are recorded/display metadata; P0 does not claim full dimensional validation.
- Lags are fixed positive prepared-period lags. Dynamic or target-optimized lag search is excluded.
- Rolling means are trailing only; there is no centered or future-looking window.
- Outlier reference populations are all nonmissing rows or an explicit UTC date range. They are not
  automatically recomputed from upstream filters.
- An inactive flag is retained as an all-false skipped preview with an explicit inactive audit. An
  active exclusion cannot depend on an inactive flag.
- Manual exclusions must match an existing canonical prepared timestamp; typos are rejected.
- Recipe replay does not add an input content hash or immutable run identity; that belongs to Feature
  005. It does require the same Feature 001 table for exact reproduction.
- The four outputs are all staged before replacement, but a set of four filesystem replacements is
  not a transactional database commit.
- Raw-event filtering, categorical encoding, unit algebra, residual-based exclusions, and automatic
  filter/model optimization remain outside Feature 002.

## Gate

Feature 002 is accepted. Work stops here. Feature 003 may be planned only after explicit
authorization and review of this handoff.
