# Feature 002 Acceptance Checklist

- [x] All six structured feature operations work and are saved.
- [x] No unrestricted expression evaluation exists.
- [x] Divide-by-zero and missing behavior are explicit.
- [x] Lag direction and period are unambiguous.
- [x] Rolling mean matches a hand calculation.
- [x] IQR and standard-deviation outlier flag previews work without changing the mask.
- [x] Date, non-missing, min, max, stop, flagged-row, and manual filters work.
- [x] Filter order affects results predictably and is visible.
- [x] Every applied filter reports before/after counts.
- [x] Excluding flagged or manual rows requires reasons and preserves exact timestamps/reference settings.
- [x] Filters can be disabled/re-enabled reversibly.
- [x] Feature and filter replay reproduces values and the mask.
- [x] No OLS, PLS, PCA, Streamlit, or automatic search is implemented.
- [x] Tests, linting, typing, and handoff are complete.
- [x] Work stops before Feature 003.
