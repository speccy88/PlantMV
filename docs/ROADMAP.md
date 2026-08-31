# Numbered Roadmap and Authorization Gates

## Milestones

### P0 — Working Prototype

P0 ends after Feature 004. It is the only currently committed milestone.

| Feature | Name | Depends on | Detailed now? | Authorization |
| --- | --- | --- | --- | --- |
| 001 | Data and energy foundation | none | implemented | accepted |
| 002 | Features and filtering | 001 | implemented | accepted |
| 003 | OLS and PLS modeling | 001, 002 | implemented | accepted |
| 004 | Streamlit prototype workbench | 001–003 | implemented | accepted |

**Stop gate:** after Feature 004 passes, use the prototype on real M&V work before building anything else.

### P1 — Engineering-Grade Tool

P1 is optional. Features can be authorized according to actual value; the numbering is the default order, not an excuse to build all of them.

| Feature | Name | Main value |
| --- | --- | --- |
| 005 | Reproducible model runs | freeze and identify exact model evidence |
| 006 | M&V savings application | calculate reference consumption, savings, CUSUM, and FSU |
| 007 | Advanced exploration and validation | PCA/PLS views and stronger time validation |
| 008 | PI Web API integration | remove manual export steps |

Feature 008 may be pulled forward after 004 if direct historian access becomes the highest-value need.

### P2 — Professional Product

P2 is optional and should only begin if there is a real operational or commercial reason.

| Feature | Name | Main value |
| --- | --- | --- |
| 009 | Reliability and test hardening | broader confidence, performance, recovery, migrations |
| 010 | Product packaging and professional UX | installer, release process, polished supported interface |

## Feature lifecycle

For each P0 feature:

1. clarify the feature specification;
2. create or update its technical plan;
3. create its task list;
4. analyze cross-document consistency;
5. implement only that feature;
6. pass its acceptance checklist;
7. write a handoff;
8. wait for authorization.

Features 001–004 are planned, implemented, and accepted. The P0 stop gate is active; use version
0.1.0 on real M&V work before authorizing any later feature.

## Batch authorization

Fred may authorize a range, for example “implement Features 001 through 004.” In that case the agent must still treat every feature as a hard gate:

```text
001 implement → test → accept
002 plan → implement → test → accept
003 plan → implement → test → accept
004 plan → implement → test → accept
STOP
```

Failure at one gate stops progression. No code for Feature 005 or later may be added.

## Change policy

Actual prototype use may reorder, delete, or simplify later features. The roadmap is a decision aid, not a contractual promise to implement everything.
