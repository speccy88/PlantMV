# Open Decisions

These questions are deliberately visible. They do not all block P0, but they must be resolved before a formal M&V claim where noted.

| ID | Question | P0 handling | Required before |
| --- | --- | --- | --- |
| OD-001 | For an official PLS M&V model, what variable-significance evidence does Hydro-Québec accept instead of, or in addition to, OLS t-statistics and p-values? | label PLS method acceptance as unresolved | formal PLS qualification |
| OD-002 | What CV(RMSE) degrees-of-freedom convention should be used for a formally accepted PLS model? | show shared prediction CV(RMSE); do not label it HQ-qualified | formal PLS qualification |
| OD-003 | Does a composite feature count as one relevant variable or must its distinct raw source variables also count toward the Hydro-Québec limit of five? | show both counts; default to no more than five model terms | official model submission |
| OD-004 | What exactly does the selected `JIW-TOT-9000` export value represent, and does its timestamp mark the interval start, interval end, or sample time? | user must select source semantics and timestamp role in Feature 001 | first trusted dataset |
| OD-005 | Is the plant day midnight-to-midnight or another local boundary? | configurable; default `00:00` | first official daily model |
| OD-006 | What minimum period coverage should qualify an hourly/day row? | configurable and reported; no silent default exclusion | first official model |
| OD-007 | What production variable and threshold define a true mill shutdown versus low operation? | user-configured in Feature 002 | production-stop filter use |
| OD-008 | Must P0 export both HTML and XLSX, or is one format sufficient? | resolved in 0.1.0: Feature 004 exports both | resolved |

## Stakeholder follow-up wording

Suggested question to Hydro-Québec:

> For a PLS model used in the SGE M&V context, do you still require variable-level t-statistics and p-values exactly as written in the guide, or is a PLS-specific validation package—such as component selection, cross-validation/Q², VIP, and coefficient stability—acceptable? Also, which CV(RMSE) convention should be used for PLS?
