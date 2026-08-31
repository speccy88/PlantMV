# Implementation Sequence and Copy-Paste Prompts

## Recommended mode: one feature at a time

### Step 001

Use `KICKOFF_PROMPT.md`.

After implementation, require evidence for every item in `specs/001-data-energy-foundation/checklist.md`.

### Step 002

After Feature 001 passes, use:

> Feature 001 is accepted. Prepare the detailed Spec Kit plan and tasks for `specs/002-features-filters/spec.md`. Do not implement yet. Keep the specification boundary unchanged unless a conflict with the completed Feature 001 is documented. After I approve the plan and tasks, implement Feature 002 only, run its acceptance checklist, and stop. Do not create model or UI code.

### Step 003

After Feature 002 passes, use:

> Features 001 and 002 are accepted. Prepare the detailed plan and tasks for `specs/003-ols-pls-modeling/spec.md`. Preserve fair OLS/PLS comparison on identical rows and the statistical contract. Do not invent PLS t-statistics or p-values. After I approve the plan and tasks, implement Feature 003 only, run its acceptance checklist, and stop. Do not create Streamlit or future-feature code.

### Step 004

After Feature 003 passes, use:

> Features 001 through 003 are accepted. Prepare the detailed plan and tasks for `specs/004-streamlit-prototype/spec.md`. Build only the Streamlit workbench, project save/load, run history, and exports around the existing core. Do not move calculations into UI code. After implementation, run the Feature 004 checklist and the complete P0 definition of done. Mark the prototype 0.1.0 and stop. Do not implement Feature 005 or later.

## Authorized range mode: Features 001–004

Use this only when the agent can maintain hard stage gates:

> Implement Features 001 through 004 in numerical order. Feature 001 already has a plan and tasks. For each later feature, create its plan and tasks only after the preceding feature passes all tests and acceptance criteria. Do not overlap feature implementation. At each gate, fix failures before continuing and write a short handoff. Stop permanently after Feature 004 passes the full P0 definition of done. Do not implement, scaffold, or optimize for Features 005–010 beyond the architecture guardrails already specified.

## After the prototype

Do not automatically continue.

First use version 0.1.0 on real datasets and record friction in `docs/BACKLOG.md`. Then authorize the single future feature with the greatest demonstrated value.
