# P0 Working Prototype — Definition of Done

The prototype is complete only when all items below work with at least one real or sanitized mill dataset.

## Data and energy

1. [x] Import CSV, XLSX, and Parquet.
2. [x] Select timestamp, target, and process columns.
3. [x] Configure source time zone and plant time zone.
4. [x] Declare whether the target is interval-average MW, instantaneous MW, or interval MWh.
5. [x] Correctly produce hourly or daily MWh using actual interval duration.
6. [x] Correctly handle a normal day and 23-hour/25-hour DST days.
7. [x] Show duplicates, missing coverage, invalid values, and incomplete periods.

## Features and filters

8. [x] Create at least one structured ratio, interaction, fixed lag, or rolling-mean feature.
9. [x] Preview IQR or standard-deviation outlier flags and apply date, missing-value, min/max, production-stop, flagged-row, and manual-exclusion filters.
10. [x] Keep detection separate from exclusion, show row counts before and after every filter, and retain an included-row mask.

## Modeling

11. [x] Select no more than five model terms by default.
12. [x] Fit OLS and display coefficients, standard errors, t, p, confidence intervals, R², adjusted R², RMSE, CV(RMSE), VIF, and DW.
13. [x] Fit PLS and display selected component count, original-space coefficients, VIP, scores/loadings data, R², RMSE, CV(RMSE), and DW.
14. [x] Use exactly the same eligible observations for OLS and PLS comparison.
15. [x] Apply one chronological training/validation split and display both periods separately.
16. [x] Show actual-versus-predicted, residuals over time, predicted-versus-actual, correlation, PLS VIP, and basic PLS score/loading views.
17. [x] Clearly label PLS Hydro-Québec method acceptance as unresolved rather than inventing compliance.

## Project use

18. [x] Save a project as versioned JSON plus Parquet artifacts.
19. [x] Reopen the project and reproduce the same prepared data and model results within defined tolerance.
20. [x] Keep a simple run history.
21. [x] Export a readable HTML report and an XLSX result workbook.
22. [x] Run locally with a documented command such as `streamlit run app.py`.
23. [x] Complete one end-to-end walkthrough without editing Python code.

## Quality gate

24. [x] High-risk numerical tests pass.
25. [x] The reusable core has no Streamlit dependency.
26. [x] No plant credentials or real project data are committed.
27. [x] Known limitations and open decisions are visible in the application or report.

## Stop rule

When these criteria pass, mark the prototype as version `0.1.0`, stop feature development, and use it for real model discovery.

A future feature is authorized only after prototype use identifies a specific need or a professional-product decision is made.
