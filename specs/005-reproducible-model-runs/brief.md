---
sequence: 005
milestone: P1-engineering-grade
status: parked
depends_on: [004]
required_for_prototype: false
---

# Feature 005 Brief — Reproducible Model Runs

## Purpose

Turn useful prototype runs into durable evidence that can be frozen, compared, and migrated safely.

## Likely outcomes

- separate execution UUID from deterministic content hash;
- hash data snapshot, preparation recipe, selected rows, model settings, and software versions;
- immutable frozen candidate/baseline artifacts;
- versioned exclusion reasons;
- project-schema migration framework;
- sensitivity diff between two runs.

## Entry criterion

Authorize only after P0 use shows that basic JSON/run history is insufficient or before a model is relied upon formally.

## Not decided yet

Database choice, signing, central storage, and multi-user workflow remain out of scope.
