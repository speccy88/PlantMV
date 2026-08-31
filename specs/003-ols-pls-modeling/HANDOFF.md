# Feature 003 Handoff — OLS and PLS Modeling Core

**Status:** accepted
**Accepted:** 2026-08-31
**Scope boundary:** Feature 003 only; no Streamlit, PCA, automatic search, advanced validation,
savings application, or Feature 004 code was added.

## Delivered outcome

Feature 003 consumes the accepted Feature 002 `prepared_features.parquet` and
`included_rows.parquet` artifacts and fits OLS and PLS as peer linear candidates through a headless,
typed API.

One `SharedModelDataset` is built before either method runs. The two Feature 002 tables are joined
one-to-one by unique, timezone-aware `period_start_utc`, not by row position. The Feature 002 mask is
applied, followed by one common complete-case test across Y and every selected X term, and finally
one saved chronological split. OLS and PLS therefore cannot silently remove different rows or use
different train/validation periods.

The model-run contract supports a cutoff or explicit half-open training/validation ranges. Random
splitting is not represented. Validation must be later and non-overlapping, training must have
positive OLS residual degrees of freedom, and validation must have at least two observations.

The default term limit is five. A higher limit requires an explicit saved `model_term_limit`
override and remains visibly nonstandard. Feature 002 formulas are recursively expanded so every run
records both selected model-term count and distinct raw-source count. Composite counting remains
labelled as open decision OD-003.

## OLS implementation

OLS uses statsmodels with an explicit intercept, full-rank design, classical covariance, verified
Student-t inference, and training-only estimation. It exports:

- intercept and coefficients;
- standard errors, two-sided t statistics and p values;
- 95% Student-t confidence intervals;
- R² and adjusted R²;
- residual degrees of freedom and design rank;
- regression RMSE/CV(RMSE) using `SSE / (n-k-1)`;
- separate common prediction RMSE/CV(RMSE) using `SSE / n`;
- residual bias and Durbin–Watson for train and validation;
- intercept-aware VIF by term and maximum-VIF metadata;
- predictions, actual-minus-predicted residuals, and coefficient signs.

Hydro-Québec-oriented checks retain provenance and strict unrounded comparisons for term count, R²,
daily regression CV(RMSE), and each explanatory-term t/p value. Hourly CV is not evaluated because
the reviewed guide states no hourly threshold. Durbin–Watson is a manual-review value; the core does
not invent a fixed guide band. Filter-created chronology gaps are counted and disclosed. The label
also states that complete Hydro-Québec validity is not evaluated by this P0 screening.

CV(RMSE) is null with an explicit reason when mean actual consumption is not positive. R² is null for
an insufficient or constant actual series, and DW is null for zero residual sum of squares; no JSON
NaN or Infinity is emitted.

## PLS implementation

PLS uses scikit-learn `PLSRegression` with a user-selected component count. X and Y centering and
sample-standard-deviation scaling are learned from training rows only and saved. Component count is
bounded by terms, centered-X numerical rank, and training rows.

The conventional raw-variable equation is exported as:

```text
prediction = conventional_intercept + X @ original_space_coefficients
```

The conventional intercept is deliberately calculated as `mean(Y) - mean(X) @ coefficients`; the
raw scikit-learn `intercept_` is not misrepresented as the raw-X equation intercept. Both training
and validation predictions are parity-checked against scikit-learn using a scale-aware forward-error
bound derived from float64 epsilon, equation operation count, and raw/centered equation magnitudes.
The maximum observed discrepancy and maximum bound are persisted. This covers cancellation from
large predictor offsets without falling back to a loose global tolerance.

PLS outputs include original-space coefficients/signs, train-derived centers/scales, VIP, train and
validation scores, X weights, X loadings, X rotations, available Y loadings, prediction metrics, DW,
and recorded fit warnings. Its result schema has no ordinary OLS standard-error, t, p, or confidence-
interval fields and always displays:

> PLS candidate — Hydro-Québec method review required

VIP is an importance diagnostic only.

## Fair comparison and persistence

The paired result contains four common comparison records: OLS train, OLS validation, PLS train, and
PLS validation. Each record uses the same metric definitions and includes row count, prediction R²,
prediction RMSE/CV(RMSE), residual bias, and DW. Method-specific context separately records OLS
maximum VIF, PLS component count/VIP, and both coefficient-sign maps.

Feature 003 writes seven staged artifacts, replacing the JSON commit marker last:

- `model_run.json`;
- `model_rows.parquet`;
- `predictions.parquet`;
- `residuals.parquet`;
- `pls_terms.parquet`;
- `pls_scores.parquet`;
- `pls_components.parquet`.

The JSON contains the replay recipe, shared-row/split audit, lineage, both statistical summaries,
comparison records, validation-reuse label, library versions, artifact schemas/counts, and a declared
`rtol=1e-9`, `atol=1e-12` replay contract. Before fitting, Feature 003 deterministically reproduces
the complete Feature 002 recipes, audits, feature values, and filter mask; table order is normalized
by the unique UTC row key. `replay_model_run()` then refits in memory and checks the regenerated
manifest plus all six saved Parquets. Non-float values and dtypes are exact, row timestamps must be
UTC, and intended finite float columns use exactly
`abs(actual - expected) <= absolute + relative * abs(expected)`. A mismatch raises an actionable
persistence error before any requested replay output is written.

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
174 passed
All files formatted
All checks passed!
Success: no issues found in 18 source files
```

The suite includes all 87 accepted Feature 001/002 tests plus 87 Feature 003 tests covering strict
recipes, split chronology, UTC identity joins, common missingness, recursive lineage, direct
statsmodels parity, both RMSE conventions, Student-t inference, VIF/DW, direct scikit-learn parity,
train-only PLS scaling, scale-aware raw-space equation parity, fixed VIP arithmetic, latent table
schemas, honest PLS fields/label, seven-artifact persistence, Feature 002 provenance replay, exact
artifact schemas, asymmetric tolerances, changed-input detection, and saved-wrapper replay.

## Known limitations retained honestly

- PLS formal Hydro-Québec acceptance remains unresolved; no coefficient significance is invented.
- OLS checks are candidate screening, not a frozen baseline or complete validity/approval decision.
- P0 supports one chronological split. Component optimization, rolling/nested validation, Q², and
  bootstrap inference are later work.
- Exact-rank-deficient OLS candidates are refused because unique coefficients and `n-k-1` inference
  cannot be defended; strongly correlated full-rank candidates remain visible through VIF and PLS.
- Replay now detects changed model evidence and inconsistent Feature 002 recipes/audits/tables, but
  cryptographic input identities, immutable runs, and migration infrastructure remain Feature 005.
- Multi-file replacement is staged and writes JSON last, but it is not a transactional database
  commit.
- Direct trusted-library parity is committed with sanitized synthetic fixtures. No historical plant
  parity claim is made because no safe, independently frozen historical golden fixture exists here.
- The headless API still requires Python or JSON editing. The no-code local workbench is Feature 004.

## Gate

Feature 003 is accepted. Work stops here. Feature 004 may be planned and implemented only under the
existing prototype authorization; no later feature is implied.
