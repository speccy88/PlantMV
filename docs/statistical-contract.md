# Statistical and M&V Contract

**Contract version:** 2.0.0
**Primary source:** Hydro-Québec, *Guide technique de Mesurage et vérification — Programme Système de gestion de l’énergie (SGE)*, especially sections 3.6, 3.7, 3.13.3, 3.13.4, and Annex D.
**Stakeholder input:** direct OLS/PLS email from Jeffrey Byrns, Hydro-Québec, reproduced in `docs/stakeholder-guidance.md`.

This contract separates four classes of statements:

| Label | Meaning |
| --- | --- |
| **HQ guide requirement** | directly stated in the supplied guide |
| **Stakeholder guidance** | direct practical guidance, not a published standard |
| **Prototype policy** | engineering choice for P0 |
| **Open decision** | must not be presented as resolved |

## 1. Target and time semantics

Initial target metadata:

| Property | Initial value |
| --- | --- |
| PI tag/alias | `dlb.pi.jiw-tot-9000/PLOT` / `MW_INST_CONSOMME_USINE` |
| Expected physical quantity | electrical power |
| Expected source unit | MW |
| P0 output | hourly or daily MWh |
| Plant time zone | `America/Toronto` |

The source semantics MUST be declared as one of:

1. **interval-average power** — each value is the average MW for a defined interval;
2. **instantaneous power sample** — values are point samples integrated between timestamps;
3. **interval energy** — values are already MWh for intervals.

The timestamp role MUST also be explicit: `sample_time`, `interval_start`, or `interval_end`. An interval-average or interval-energy export must not be assumed to start at its displayed timestamp when the historian actually timestamps the interval end.

For interval-average power:

\[
E_i = P_i \Delta t_i
\]

For instantaneous samples, P0 uses trapezoidal integration between consecutive valid points:

\[
E_i = \frac{P_i + P_{i+1}}{2}\Delta t_i
\]

This is an explicit linear-interpolation assumption. It is applied only when the gap is within the configured maximum valid gap; larger gaps contribute no valid energy and are flagged.

For interval energy, values are summed after unit validation and assigned using their declared interval boundaries.

No integration method may extrapolate silently across an unknown interval. Coverage and incomplete periods must be reported.

A plant-local day may contain 23, 24, or 25 hours. A fixed `MW × 24` shortcut is not the default.

## 2. Frequency policy

**HQ guide requirement:** models should normally use daily intervals. A weekly model may better represent a delay of several days; weekly is preferred over monthly when daily data is unavailable.

**P0 policy:** support hourly and daily only.

- Daily is the default M&V candidate interval.
- Hourly is exploratory and has no Hydro-Québec CV(RMSE) threshold in the reviewed guide.
- Weekly and monthly are deferred.

## 3. Linear model roles

### OLS

\[
y_i = \beta_0 + \sum_{j=1}^{k}\beta_j x_{ij} + \varepsilon_i
\]

OLS is fitted with an intercept and provides conventional coefficient inference.

### PLS

PLS constructs latent scores from correlated X variables, but its final prediction remains linear in the original variables:

\[
\hat y = \beta_0 + \sum_{j=1}^{k}\beta_j x_j
\]

**Stakeholder guidance:** the OLS/PLS choice depends on multicollinearity, and PLS may be more robust for industrial variables.

**P0 policy:** both methods are first-class and may be saved, compared, and exported.

**Open decision:** formal Hydro-Québec PLS inference and CV(RMSE) treatment are not yet confirmed.

## 4. OLS outputs and inference

For OLS, P0 must calculate:

- intercept and coefficients;
- standard errors;
- two-sided t-statistics and p-values;
- confidence intervals;
- residuals and fitted values;
- R² and adjusted R²;
- RMSE and CV(RMSE);
- Durbin-Watson;
- VIF for each X;
- training and chronological-validation prediction metrics.

Residual degrees of freedom are:

\[
df = n-k-1
\]

A normal-distribution approximation must not replace the Student t distribution for an OLS compliance table.

### OLS fit statistics

\[
R^2 = 1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
\]

\[
R^2_{adj} = 1-(1-R^2)\frac{n-1}{n-k-1}
\]

The OLS regression RMSE convention used for the Hydro-Québec-oriented table is:

\[
RMSE_{reg} = \sqrt{\frac{\sum_i(y_i-\hat y_i)^2}{n-k-1}}
\]

\[
CV(RMSE)_{reg} = 100\frac{RMSE_{reg}}{\bar y}
\]

This convention must be named in exported metadata and parity-tested against the historical project implementation.

### Coefficient significance

\[
t_j = \frac{\hat\beta_j}{SE(\hat\beta_j)}
\]

**HQ guide requirement for every relevant variable:**

- \(|t_j| > 2.00\);
- \(p_j < 0.05\).

The coefficient sign and physical meaning remain an engineering review.

## 5. PLS outputs

P0 must calculate and record:

- selected number of latent components;
- X and Y scaling/centering parameters;
- original-variable-space intercept and coefficients;
- X scores, X weights, and X loadings as tabular artifacts;
- Y loadings where provided by the implementation;
- VIP values;
- fitted values and residuals;
- training and chronological-validation R², RMSE, and CV(RMSE);
- residual Durbin-Watson.

P0 uses a user-selected component count. Automatic component optimization, Q², bootstrap inference, and rolling validation are deferred to Feature 007.

### VIP

A standard VIP implementation may be used when independently tested and documented. For variable \(j\), one common definition is:

\[
VIP_j = \sqrt{p\frac{\sum_a SSY_a\left(w_{ja}/\lVert w_a\rVert\right)^2}{\sum_a SSY_a}}
\]

VIP is an importance diagnostic. A rule such as `VIP > 1` may be displayed as a heuristic, but it is not an OLS p-value and not an explicit Hydro-Québec requirement.

### PLS inference limitation

- Do not report ordinary OLS coefficient t-statistics or p-values for PLS.
- Do not call a PLS model Hydro-Québec qualified merely because prediction metrics are good.
- Display: **PLS candidate — Hydro-Québec method review required** until OD-001 and OD-002 are resolved.

## 6. Shared OLS/PLS comparison metrics

Fair comparison requires:

- the exact same target;
- the exact same selected feature columns;
- the exact same included-row mask;
- one common complete-case mask;
- the exact same chronological split.

For model-to-model prediction comparison, use:

\[
RMSE_{pred} = \sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2}
\]

\[
CV(RMSE)_{pred} = 100\frac{RMSE_{pred}}{\bar y}
\]

`RMSE_pred` and `CV(RMSE)_pred` are common prediction metrics. They must not be silently substituted for the OLS regression/Hydro-Québec-oriented convention in an official table.

Comparison table, at minimum:

| Metric | OLS train | OLS validation | PLS train | PLS validation |
| --- | ---: | ---: | ---: | ---: |
| R² | | | | |
| RMSE prediction | | | | |
| CV(RMSE) prediction | | | | |
| residual bias | | | | |
| Durbin-Watson | | | | |

Also show OLS maximum VIF, PLS component count, PLS VIP, coefficient signs, and row counts.

## 7. Chronological validation in P0

P0 supports one user-declared chronological training/validation split.

- Random row splitting is prohibited by default.
- Scaling for PLS must be fitted on training rows only.
- Validation rows must not influence model coefficients.
- If the validation period is used repeatedly to choose variables or PLS components, the report must label it a development validation period rather than untouched final evidence.
- Rolling-origin and nested procedures are deferred to Feature 007.

A lower training error does not automatically make one method preferable. Later-period stability may justify a slightly weaker training fit.

## 8. Hydro-Québec validity criteria

Directly from the supplied guide:

| Test | Required value |
| --- | --- |
| number of relevant variables | ≤5 |
| R² | >0.75 |
| CV(RMSE), daily | <20% |
| CV(RMSE), weekly | <10% |
| CV(RMSE), monthly | <5% |
| CV(RMSE), hourly | not stated in reviewed guide |
| Durbin-Watson | approximately 2 |
| FSU | ≤25%, otherwise approved counter-verification |
| each variable absolute t-statistic | >2.00 |
| each variable p-value | <0.05 |

The P0 application may evaluate these conventional checks for OLS.

For PLS, the application must show which guide criteria are directly computable and which depend on unresolved methodology. It must not silently translate VIP into t/p compliance.

## 9. Relevant-variable count and composite features

P0 defaults to no more than five selected model terms for a standard candidate.

The application must display both:

- number of model terms;
- number of distinct raw source columns used by those terms.

**Open decision:** how Hydro-Québec counts ratios/interactions/composite features against the five-variable limit. A formula must not be used to conceal complexity.

## 10. Multicollinearity

For OLS:

\[
VIF_j = \frac{1}{1-R_j^2}
\]

The guide requires multicollinearity to be considered but does not establish one universal mandatory VIF threshold.

P0 may display advisory bands such as:

- VIF <5: lower concern;
- 5–10: review;
- >10: strong concern.

These labels are application heuristics only.

High correlation or VIF should trigger the suggestion **Compare with PLS**, not automatic PLS selection.

## 11. Durbin-Watson

\[
DW = \frac{\sum_{i=2}^{n}(e_i-e_{i-1})^2}{\sum_{i=1}^{n}e_i^2}
\]

The guide states that DW should be approximately 2 and notes that exact bounds depend on sample size, number of variables, and significance level.

P0 displays the value and residual time plot. A 1.5–2.5 color band may be used only as a clearly labeled application heuristic.

## 12. Filters and outliers

P0 filters are engineer-controlled and recorded.

- Detection and exclusion are separate actions.
- Missing is not zero.
- Manual exclusions require a reason.
- IQR and standard-deviation rules may flag candidate outliers, but previewing a flag does not exclude the row.
- Model residuals may flag observations for investigation but may not silently delete them.
- The same filter recipe should be assessable for later reporting data.

Automated filter/model optimization is outside P0.

## 13. FSU and CUSUM — known but deferred

The guide requires CUSUM and FSU for savings reporting. They are implemented in Feature 006, not P0.

The general guide formula uses:

\[
n' = n\frac{1-\rho}{1+\rho}
\]

and an uncertainty calculation based on the 90% t statistic, coefficient of variation, baseline observations, independent observations, monitoring observations, and savings fraction \(F\).

The supplied guide explicitly gives simplified formulas:

### Monthly

\[
FSU_{monthly} = 0.73783\frac{CV(RMSE)}{F}
\]

### Daily

\[
FSU_{daily} = 0.12052\frac{CV(RMSE)}{F}
\]

`CV(RMSE)` and `F` are fractions in these equations, not percentages.

These formulas are **known but out of scope for P0**. No hourly or weekly simplified formula may be invented.

## 14. Result status labels

P0 uses honest labels:

- **Exploratory hourly model**
- **OLS candidate — guide checks passed/failed/not evaluated**
- **PLS candidate — Hydro-Québec method review required**
- **Development validation used for tuning**
- **Standard variable-count candidate** or **nonstandard >5 terms**

“Official baseline” and “verified savings” are reserved for later features with the required evidence and approvals.
