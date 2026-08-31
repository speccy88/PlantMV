# Feature 003 Tasks

Complete tasks in order. Total: 37.

## A. Contracts and shared rows

- [x] **T301** Add statsmodels and scikit-learn runtime dependencies, lock them, and include their
  versions in model manifests.
- [x] **T302** Add strict typed model-run, split-mode, and validation-reuse contracts.
- [x] **T303** Enforce unique target/terms, the default five-term limit, and an explicit saved limit
  override for nonstandard candidates.
- [x] **T304** Validate cutoff versus explicit-range fields, timezone awareness, chronological order,
  and non-overlap; provide no random-split contract.
- [x] **T305** Implement direct/saved-wrapper JSON loading with model-input paths resolved relative to
  the recipe file.
- [x] **T306** Validate and join Feature 002 feature/mask inputs one-to-one by canonical UTC period.
- [x] **T307** Build one shared included plus complete-case mask across Y and all selected X terms.
- [x] **T308** Apply the saved chronological split, retain outside-range rows visibly, and enforce
  usable train/validation row counts.
- [x] **T309** Reconstruct model-term raw lineage from Feature 002 definitions and record both counts.

## B. Shared metrics

- [x] **T310** Implement prediction R², RMSE, CV(RMSE), residual bias, and Durbin–Watson with explicit
  undefined-value handling.
- [x] **T311** Define typed metric and comparison records that cannot serialize NaN or Infinity.

## C. OLS

- [x] **T312** Fit an intercept-bearing training OLS model with statsmodels and verified Student-t
  inference.
- [x] **T313** Export intercept/term coefficients, standard errors, two-sided t/p values, and 95%
  confidence intervals.
- [x] **T314** Calculate training R², adjusted R², residual degrees of freedom, regression
  RMSE/CV(RMSE), and shared prediction metrics for both periods.
- [x] **T315** Calculate intercept-aware term VIF, maximum-VIF metadata, fitted values, residuals, and
  coefficient signs.
- [x] **T316** Implement provenance-labelled Hydro-Québec guide checks without fixed VIF/DW rules and
  keep hourly CV not evaluated.
- [x] **T317** Reject rank-deficient or otherwise unverifiable official-style OLS inference with an
  actionable modeling error.

## D. PLS

- [x] **T318** Validate selected component count and training variance with an actionable maximum.
- [x] **T319** Fit scikit-learn PLS on training rows only and record train-derived X/Y centers/scales.
- [x] **T320** Export and parity-check the conventional original-X-space intercept and coefficients.
- [x] **T321** Calculate and test VIP without translating it into t/p significance.
- [x] **T322** Produce timestamped train/validation scores and component weight/loading/rotation/
  Y-loading tables.
- [x] **T323** Calculate PLS train/validation predictions, residuals, common metrics, DW, and signs.
- [x] **T324** Enforce the unresolved Hydro-Québec label and a PLS result schema with no ordinary OLS
  t-statistic or p-value fields.

## E. Comparison, persistence, and replay

- [x] **T325** Orchestrate paired OLS/PLS fitting from the one shared dataset and common split.
- [x] **T326** Build the four-row common comparison table plus OLS VIF, PLS component/VIP, signs, and
  validation-reuse context.
- [x] **T327** Build prediction and actual-minus-predicted residual tables with structurally identical
  shared row identifiers.
- [x] **T328** Persist the versioned JSON, row mask, predictions/residuals, PLS terms, scores, and
  components through staged replacement.
- [x] **T329** Load a saved run wrapper and reproduce numerical results within its declared tolerance.
- [x] **T333** Validate replay against the saved manifest and every Parquet artifact before writing,
  using exact schema/identity checks and the declared asymmetric finite-float tolerance.
- [x] **T334** Reproduce Feature 002 recipes, full audits, feature values, and UTC-keyed filter masks
  before trusting model lineage or row inclusion.
- [x] **T335** Reject nonfinite comparison metrics/tolerances plus JSON or Parquet numeric-type and
  timezone schema drift with actionable persistence errors.

## F. Verification and handoff

- [x] **T330** Add direct statsmodels parity, metric-convention, guide-label, VIF, and DW tests.
- [x] **T331** Add direct scikit-learn parity, train-only scaling, original-space, VIP, latent-matrix,
  component-limit, shared-row, artifact, and replay tests.
- [x] **T332** Update documentation, complete the checklist, write the Feature 003 handoff, run the
  full pytest/Ruff/mypy gate, and stop before Feature 004.
- [x] **T336** Replace fixed PLS raw-equation closeness with a recorded, scale-aware forward-error
  bound and cover the large-offset/small-variation cancellation fixture.
- [x] **T337** Run the post-audit regression and quality gates, refresh the handoff evidence, and
  preserve the Feature 003 scope boundary.
