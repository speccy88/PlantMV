---
sequence: 003
milestone: P0-working-prototype
status: accepted
depends_on: [001, 002]
required_for_prototype: true
quality_target: prototype-safe
---

# Feature 003 — OLS and PLS Modeling Core

## Objective

Fit OLS and PLS as peer linear methods on exactly the same prepared observations, calculate honest method-appropriate diagnostics, and compare training with one later chronological validation period.

This feature is headless. Streamlit arrives in Feature 004.

## User stories

### US1 — Define one candidate dataset

The user selects Y, up to five model terms by default, the included-row mask, and one chronological split.

### US2 — Fit OLS

The user receives coefficients, inference, fit statistics, multicollinearity diagnostics, residuals, and train/validation predictions.

### US3 — Fit PLS

The user selects a latent-component count and receives original-space coefficients, VIP, scores/loadings artifacts, residuals, and train/validation predictions.

### US4 — Compare fairly

The user sees both methods on the exact same complete-case rows and understands where their diagnostics are not equivalent.

### US5 — Save and reproduce

The selected columns, rows, split, settings, results, and predictions can be saved and rerun.

## Functional requirements

### Shared dataset

- **FR-301** Use the Feature 002 included-row mask.
- **FR-302** Build one common complete-case mask across Y and all selected X terms before fitting either method.
- **FR-303** Default to a maximum of five model terms and display distinct raw-source count.
- **FR-304** Require a chronological cutoff or explicit train/validation date ranges.
- **FR-305** Record whether validation was used iteratively for model selection.

### OLS

- **FR-306** Fit OLS with an intercept using statsmodels or a verified equivalent.
- **FR-307** Calculate coefficients, standard errors, t, p, confidence intervals, R², adjusted R², regression RMSE/CV(RMSE), prediction RMSE/CV(RMSE), VIF, DW, residuals, and predictions.
- **FR-308** Evaluate known Hydro-Québec guide checks without inventing exact VIF/DW hard bands.
- **FR-309** Refuse an official-style inference table if the verified Student t implementation is unavailable.

### PLS

- **FR-310** Fit PLS regression with a user-selected component count.
- **FR-311** Fit X and Y scaling/centering on training rows only and record parameters.
- **FR-312** Export intercept and coefficients in original X units.
- **FR-313** Calculate VIP, X scores, X weights, X loadings, available Y loadings, fitted values, residuals, prediction R²/RMSE/CV(RMSE), and DW.
- **FR-314** Reject invalid component counts with an actionable limit.
- **FR-315** Do not calculate or display ordinary OLS t-statistics or p-values for PLS.
- **FR-316** Label PLS formal Hydro-Québec method acceptance as unresolved.

### Comparison and artifacts

- **FR-317** Compare OLS and PLS using the same rows, features, target, and split.
- **FR-318** Display train and validation row counts, R², prediction RMSE, prediction CV(RMSE), residual bias, and DW.
- **FR-319** Also report OLS max VIF, PLS component count, VIP, and coefficient signs.
- **FR-320** Produce actual-versus-predicted and residual datasets for both periods.
- **FR-321** Save a basic versioned model-run JSON plus prediction/residual Parquet files.
- **FR-322** Rerunning unchanged inputs reproduces coefficients and metrics within declared tolerance.

## Method policy

- OLS and PLS are both linear and first-class.
- PLS may be preferred when correlated industrial variables make OLS coefficients unstable, but the software does not choose automatically.
- A good PLS validation result does not turn VIP into significance testing.
- P0’s one chronological split is a practical overfit check, not a substitute for later rolling or untouched final validation.

## Non-goals

- PCA;
- automatic variable combination search;
- automatic PLS component optimization;
- Q² and bootstrap inference;
- rolling-origin/nested validation;
- FSU and CUSUM;
- formal freezing of an official baseline;
- nonlinear or tree/boosting/neural models.

## Acceptance scenarios

1. A synthetic OLS dataset reproduces trusted statsmodels coefficients and inference.
2. A correlated-X synthetic dataset demonstrates that OLS and PLS can both fit while coefficient behavior differs.
3. PLS predictions and latent matrices reproduce a trusted scikit-learn reference within tolerance.
4. OLS and PLS use identical row identifiers in train and validation.
5. PLS scaling is trained only on training rows.
6. A validation period later than training is enforced.
7. A PLS result has no t/p fields and displays the unresolved-method label.
8. Saved runs reproduce numerical results.

## Success criteria

Fred can answer, for one selected variable set: which method predicts later observations better, whether OLS coefficients are statistically stable enough to interpret, and which variables are important in PLS—without the software overstating Hydro-Québec approval.
