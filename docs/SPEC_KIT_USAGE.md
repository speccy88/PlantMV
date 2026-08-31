# Using This Package with Spec Kit

## Initialize the repository

1. Create a new private Git repository.
2. Copy this package into the repository root.
3. Install the current stable Spec Kit CLI.
4. Run `specify init --here` with the coding-agent integration you intend to use.
5. Preserve this package's `.specify/memory/constitution.md` if initialization proposes replacing it.
6. Commit the specification package before implementation begins.

## Active-feature workflow

For the current feature:

1. run the Spec Kit clarification step against the feature specification;
2. revise unresolved requirements rather than guessing;
3. run cross-artifact analysis;
4. implement the feature tasks;
5. pass the feature checklist;
6. commit the accepted feature and handoff;
7. stop.

Command names can vary by agent integration. Typical Spec Kit commands include variants of:

- `/speckit.clarify`
- `/speckit.plan`
- `/speckit.tasks`
- `/speckit.analyze`
- `/speckit.implement`
- `/speckit.converge`

For Codex skills mode, the corresponding `$speckit-*` skills may be used.

## Planning policy

- Features 001 and 002 are accepted with plans, tasks, and handoffs.
- Generate a detailed plan/tasks for Feature 003 only after reviewing the Feature 002 handoff.
- Repeat the gate for Feature 004.
- Do not generate implementation tasks for Features 005–010 until one is explicitly authorized.

## Starting prompt

Use `KICKOFF_PROMPT.md` for Feature 001 or the range prompts in `docs/IMPLEMENTATION_SEQUENCE.md`.

## Completion

After Feature 004 passes the full P0 definition of done, tag `0.1.0`, record known limitations, and stop development while the prototype is used on real M&V work.
