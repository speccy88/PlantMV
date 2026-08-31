---
sequence: 002
milestone: P0-working-prototype
status: accepted
depends_on: [001]
required_for_prototype: true
quality_target: prototype-safe
---

# Feature 002 — Features and Filtering

## Objective

Allow Fred to prepare candidate model columns and an auditable included-row set without editing Python code or using an unrestricted expression language.

## User stories

### US1 — Build a simple derived feature

The user selects an operation and source columns, previews the result, names it, adds a unit label and rationale, and saves the recipe.

### US2 — Add a lag or rolling mean

The user can shift a prepared-period column by a clear number of hourly/daily periods or calculate a trailing mean with explicit window behavior.

### US3 — Flag and filter understandable conditions

The user previews IQR or standard-deviation outlier flags, then applies ordered date, missing-value, min/max, production-stop, flagged-row, and manual-exclusion rules while seeing rows before and after every step.

### US4 — Reproduce preparation

Saving and reopening the project recreates the same derived columns and included-row mask.

## Functional requirements

- **FR-201** Operate on the prepared regular-period table from Feature 001.
- **FR-202** Support structured operations: add, subtract, multiply/interaction, divide/ratio, fixed lag, and trailing rolling mean.
- **FR-203** Never use arbitrary Python `eval`.
- **FR-204** Division behavior declares zero-denominator handling; default result is missing plus warning.
- **FR-205** Lag is expressed in prepared periods and the UI/report states which direction the X variable moved relative to Y.
- **FR-206** Rolling mean records window length, minimum periods, and whether the current row is included.
- **FR-207** Every feature stores name, operation, inputs, unit label, rationale, and order.
- **FR-208** Reject duplicate feature names, cyclic dependencies, and unsupported operations.
- **FR-209** Support candidate outlier flags using configurable IQR and standard-deviation rules on a selected column and declared reference rows.
- **FR-210** Support ordered filters: date range, require non-missing, minimum, maximum, production-stop threshold, explicitly selected outlier flag, and manual timestamp exclusion.
- **FR-211** Every flag/filter stores a name, rule, reason, active state, reference population, rows before, rows after, and affected timestamps.
- **FR-212** Detection and exclusion remain distinct; a preview or saved outlier flag does not change the included-row mask until the user applies an exclusion.
- **FR-213** Missing is never interpreted as zero.
- **FR-214** Produce `feature_recipe.json`, `filter_recipe.json`, `prepared_features.parquet`, and `included_rows.parquet`.
- **FR-215** Replaying the recipes against the same Feature 001 output reproduces the same results.

## P0 limitations

- no free-form parser;
- no dynamic/optimized lag;
- no categorical encoding beyond a future feature;
- no automated or target-optimized outlier removal;
- no model-residual-based automatic exclusions;
- no full Pint dimensional validation;
- no raw-event filtering before Feature 001 aggregation.

## Acceptance scenarios

1. A ratio with a zero denominator creates missing values and a warning, not infinity.
2. A one-day lag aligns by prepared daily period and clearly displays direction.
3. A three-period trailing mean produces the expected hand-calculated values.
4. An IQR or standard-deviation rule previews flagged rows without changing the included mask.
5. Applying exclusion of those flags requires a reason and records the reference population and threshold.
6. A production-stop rule excludes low-production days and records the threshold and reason.
7. A manual exclusion records the exact timestamp and required comment.
8. Disabling a filter restores its rows without deleting the rule.
9. Saved recipes reproduce feature values and the included mask.

## Success criteria

Fred can create the common formulas/lags used in the historical modeling work, filter stops and known bad rows, and inspect exactly what changed without editing code.
