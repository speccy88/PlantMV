---
sequence: 008
milestone: P1-engineering-grade
status: parked
depends_on: [001, 004]
required_for_prototype: false
---

# Feature 008 Brief — PI Web API Integration

## Purpose

Remove manual export steps while preserving reproducible data semantics.

## Likely outcomes

- searchable tag catalog and aliases;
- recorded/calculated/interpolated/summary extraction modes;
- explicit PI value semantics;
- local cache and source fingerprint;
- quality flag handling;
- credential storage outside project files;
- mocked adapter tests;
- reconciliation against manual exports and Hydro-Québec measurements.

## Entry criterion

May be authorized directly after Feature 004 if manual exports are the largest practical burden.

## Reuse

Use behavior from the historical PI client as evidence, not as an unchanged production module.
