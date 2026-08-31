# Feature 003 Implementation Plan

## Scope

Feature 003 adds a headless OLS/PLS modeling core on top of the accepted Feature 002 feature table
and included-row mask. Both methods consume one shared complete-case dataset and one chronological
split. The feature saves inspectable model artifacts and supports deterministic numerical replay.

This feature does not add Streamlit, PCA, automatic variable or component search, residual-based
row exclusion, rolling validation, CUSUM, FSU, or baseline freezing.

## Technical context

- Python 3.12, pandas, NumPy, Pydantic v2, and PyArrow from Features 001–002;
- statsmodels for OLS estimation, Student-t inference, VIF, and Durbin–Watson;
- scikit-learn `PLSRegression` for the PLS algorithm and latent matrices;
- versioned strict Pydantic model-run recipes and deterministic JSON/Parquet persistence;
- pytest, Ruff, and strict mypy as the quality gate.

The two statistical libraries become normal runtime dependencies. Their exact installed versions are
recorded in the model-run manifest.

## Repository additions

```text
src/plant_energy_modeler/
├── model_config.py              # Typed model/split recipe and replay loader
├── modeling.py                 # Shared rows, lineage, split, and paired orchestration
├── metrics.py                  # Common prediction metrics and comparison rows
├── ols.py                      # OLS inference, diagnostics, and HQ guide labels
├── pls.py                      # PLS fit, scaling, original-space terms, VIP, latent tables
└── project.py                  # Incremental Feature 003 artifact persistence/replay

tests/
├── test_model_config.py
├── test_model_dataset.py
├── test_model_metrics.py
├── test_ols.py
├── test_pls.py
└── test_model_pipeline_roundtrip.py
```

## Model-run recipe

`ModelRunRecipe` records:

- schema, project, creation, and application versions;
- paths to `prepared_features.parquet`, `included_rows.parquet`, and the Feature 002 feature recipe;
- target column and ordered model terms;
- prepared frequency for frequency-specific guide labeling;
- the default model-term limit of five, with any higher limit requiring an explicit saved override;
- either one UTC cutoff or two explicit non-overlapping, chronological half-open UTC ranges;
- user-selected PLS component count;
- whether validation has already been used iteratively for selection.

Target and term names must be unique and nonblank. The model term count must not exceed the saved
limit. Split timestamps must be timezone-aware. Random splitting is not represented in the contract.

## Shared dataset and lineage

The Feature 002 feature table and included-row mask are joined one-to-one by canonical
`period_start_utc`; positional alignment is never assumed. Both inputs must have complete, unique,
timezone-aware row identifiers and exactly the same identifier set.

The selected target and every selected term must be numeric. Included rows are reduced once by one
common complete-case test across all selected columns. Missing selected values are excluded visibly;
nonmissing infinity is rejected rather than treated as missing. The resulting rows are ordered
chronologically and assigned to training or validation by the saved split. Explicit-range rows
outside both ranges remain visible in the row-mask artifact but are not fitted.

The shared row-mask audit records input, Feature 002 included, complete-case, outside-split,
training, and validation counts. Training must contain enough rows for OLS residual degrees of
freedom, and validation must contain at least two rows for meaningful prediction diagnostics.

Raw-source lineage is reconstructed from the ordered Feature 002 definitions. A direct model term
has itself as raw lineage; a composite term recursively expands to distinct leaf source columns.
Both the number of selected model terms and the distinct raw-source count are saved. The latter is
shown as an open Hydro-Québec counting question, never used to hide composite complexity.

## OLS method

OLS is fitted on training rows with an explicit intercept through statsmodels. The design must have
the expected full rank and positive residual degrees of freedom before an official-style inference
table is returned. The fit explicitly uses Student-t inference; a missing or non-Student-t inference
path is rejected.

The result contains:

- intercept and term coefficients, standard errors, two-sided t statistics, p values, and 95%
  confidence intervals;
- training R² and adjusted R²;
- training regression RMSE and CV(RMSE) using `SSE / (n-k-1)`;
- shared prediction R², RMSE, CV(RMSE), residual bias, and Durbin–Watson for training and validation;
- intercept-aware VIF for each X term and maximum-VIF metadata;
- fitted values and residuals for both periods;
- coefficient signs and explicit guide-check records.

Guide checks keep their provenance. The term-count, R², daily regression CV(RMSE), and every-term
t/p checks are machine-evaluated. Hourly CV(RMSE) is marked not stated in the reviewed guide.
Durbin–Watson is reported for manual review because the guide says approximately two but supplies no
universal fixed band. VIF is diagnostic only; no invented mandatory threshold is applied.

## PLS method

One scikit-learn `PLSRegression` model is fitted on the exact same training rows. Centering and
sample-standard-deviation scaling are learned from training X and Y only and recorded. Validation
never influences fit or scaling.

The selected component count must be at least one and no greater than the actionable limit derived
from training rows and selected terms. Every training X term and Y must have usable variance.

The result contains:

- conventional original-variable equation coefficients and intercept such that
  `prediction = X @ coefficients + intercept`;
- X/Y centers and scales;
- user-selected component count;
- X scores for both periods, X weights, X loadings, X rotations, and available Y loadings;
- VIP using the documented score/weight/Y-loading definition;
- shared prediction metrics, fitted values, residuals, and Durbin–Watson for both periods;
- coefficient signs;
- the exact label `PLS candidate — Hydro-Québec method review required`.

No PLS result model, table, JSON object, or Parquet artifact has ordinary OLS t-statistic or p-value
fields. VIP remains an importance diagnostic, not a significance substitute.

## Fair comparison

Paired fitting creates one four-row comparison table: OLS training, OLS validation, PLS training,
and PLS validation. Every row contains method, period, shared row count, prediction R², prediction
RMSE, prediction CV(RMSE), residual bias, and Durbin–Watson. Method-specific context records OLS
maximum VIF, PLS component count, VIP, and coefficient signs without implying equivalence.

One combined actual/predicted/residual table uses the same canonical timestamp and split rows for
both methods. Equality of OLS and PLS row identifiers is therefore structural, not a post-hoc check.

## Artifacts and replay

Feature 003 writes:

- `model_run.json` — versioned replay recipe, row/split audit, lineage, both result summaries,
  comparison records, declared numerical tolerance, warnings/labels, and library versions;
- `model_rows.parquet` — the auditable included/complete-case/selected/split mask;
- `predictions.parquet` — target and OLS/PLS predictions on the shared rows;
- `residuals.parquet` — actual-minus-predicted residuals on exactly the prediction row keys;
- `pls_terms.parquet` — original-space coefficients, VIP, and X center/scale by term;
- `pls_scores.parquet` — timestamped train/validation X scores;
- `pls_components.parquet` — X weights/loadings/rotations and available Y loadings by component.

All files are staged before replacement. JSON is sorted UTF-8 and rejects NaN/Infinity. Before a
model fit, the Feature 002 wrapper versions, recipe-derived audits, and UTC-keyed tables are
reproduced and compared. A saved `model_run.json` wrapper can then be refit. Replay requires exact
JSON/schema/identity types and applies the declared asymmetric tolerance only to intended finite
float results: `abs(actual - expected) <= absolute + relative * abs(expected)`. The regenerated
manifest and every saved Parquet are checked before optional replay output is written. Immutable run
identities and input hashing remain Feature 005 work.

## Test strategy

### Contracts and rows

- default five-term limit and explicit higher-limit behavior;
- split-mode field validation, timezone awareness, and chronological/non-overlap rules;
- path resolution from direct and saved-wrapper recipes;
- exact identifier join and errors for missing, duplicate, or mismatched mask rows;
- one common complete-case mask across Y/all X and visible count audit;
- chronological cutoff and explicit ranges, including outside-range rows;
- derived-feature raw lineage and distinct raw-source count;
- insufficient train/validation rows, nonnumeric columns, and nonfinite values.

### OLS

- coefficient, standard-error, t, p, confidence-interval, R², adjusted-R², and fitted-value parity
  with an independent direct statsmodels reference;
- hand-calculated regression versus prediction RMSE/CV conventions and residual degrees of freedom;
- direct VIF and Durbin–Watson parity;
- validation predictions use the training fit;
- guide checks, hourly not-evaluated CV, and qualitative DW handling;
- rank/variance and inference failure messages.

### PLS

- direct `PLSRegression` prediction, score, weight, loading, rotation, and Y-loading parity;
- train-only centers/scales despite shifted validation values;
- original-space equation prediction parity, including a scale-aware floating-point forward-error
  test for a large-offset/small-variation cancellation case;
- hand-checked VIP values and shape checks;
- actionable component limits and zero-variance failures;
- absence of t/p fields and exact unresolved-method label.

### Paired pipeline and persistence

- correlated-X comparison with identical train/validation identifiers;
- four common comparison rows plus method-specific context;
- all seven artifacts exist with stable columns and exact persisted dtypes;
- direct rerun and saved-wrapper replay reproduce coefficients, metrics, latent values, and
  predictions within the declared asymmetric tolerance;
- replay rejects changed training data, stale Feature 002 recipe/audit combinations, corrupted
  bool/integer/timestamp schemas, changed UTC timezone metadata, and tampered saved results;
- AST/dependency checks confirm no Streamlit, PCA, automatic search, CUSUM, or FSU implementation.

## Main risks and mitigations

| Risk | Mitigation |
| --- | --- |
| OLS and PLS silently use different rows | build one immutable shared dataset before either fit |
| validation leakage into PLS scaling | fit one estimator on training arrays only; test shifted holdout |
| scikit-learn intercept is misinterpreted | export and parity-test the conventional original-space equation |
| PLS VIP is presented as significance | separate PLS schema with no t/p fields and mandatory unresolved label |
| regression and prediction RMSE are conflated | distinct field names, formulas, and parity tests |
| composite formulas hide >5 raw variables | persist both term count and recursively expanded raw-source count |
| VIF/DW application bands become fake rules | preserve values/provenance and qualitative manual-review status |
| saved floats contain NaN/Infinity | map undefined diagnostics to typed null/status values before JSON |
| replay accepts changed data or schema | reproduce Feature 002, refit in memory, compare every saved result, and write only after parity passes |
| persistence grows into Feature 005 | no immutable IDs, migration framework, or input content hashes |
| scope crosses into UI/advanced validation | no Streamlit, PCA, search, FSU/CUSUM, Q², bootstrap, or rolling split |

## Acceptance gate

Run:

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
```

Then complete `acceptance-checklist.md`, write `HANDOFF.md`, and stop before Feature 004.
