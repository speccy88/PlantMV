# Architecture Guardrails

## Goal

Preserve a credible path to professional hardening without paying the complexity cost before the prototype proves useful.

## Dependency direction

```text
Streamlit UI (Feature 004)
          ↓
application functions
          ↓
configuration / preparation / features / filters / models / metrics
          ↓
JSON + Parquet adapters
```

Lower layers must not import higher layers.

## Target P0 repository shape

```text
plant-energy-modeler/
├── app.py                         # introduced in Feature 004
├── src/plant_energy_modeler/
│   ├── config.py
│   ├── ingestion.py
│   ├── timebase.py
│   ├── energy.py
│   ├── aggregation.py
│   ├── quality.py
│   ├── features.py                # Feature 002
│   ├── filters.py                 # Feature 002
│   ├── model_config.py            # Feature 003 model/split contracts
│   ├── modeling.py                # Feature 003 shared rows and lineage
│   ├── ols.py                     # Feature 003
│   ├── pls.py                     # Feature 003
│   ├── metrics.py                 # Feature 003
│   ├── project.py                 # Features 001–004, incrementally
│   └── reporting.py               # Feature 004
├── tests/
├── examples/
├── pyproject.toml
└── README.md
```

This is a guide, not a requirement to create empty modules early.

## Cheap future-proofing required now

- normal Python package under `src/`;
- typed configuration objects;
- `schema_version` in saved projects;
- deterministic processing order;
- UI-independent calculations;
- exact model and library settings recorded;
- stable internal names;
- high-risk numerical tests;
- data and secrets excluded from source control.

## Premature complexity prohibited in P0

- microservices;
- server API;
- authentication and roles;
- plug-in framework;
- background job queue;
- central database;
- telemetry;
- automated deployment;
- generic workflow engine;
- multi-user concurrency;
- installer or code signing;
- automatic model and filter optimization.

## Persistence

P0 uses understandable files:

```text
projects/<project-name>/
├── project.json
├── source_snapshot.parquet        # optional local copy
├── prepared_data.parquet
├── included_rows.parquet
├── runs/
└── reports/
```

Feature 005 may add hashes, immutable runs, and migrations. A database may be evaluated only when file-based persistence creates a demonstrated problem.

## Configuration

Use Pydantic models and serialize to JSON. Reject malformed configurations with actionable messages.

The schema should be simple enough that Fred can inspect it manually.

## Testing by milestone

### P0

Test correctness-critical behavior and one complete workflow. Do not chase a global coverage percentage.

### P1

Add run-manifest, savings, PI adapter, advanced validation, and migration tests as those features are implemented.

### P2

Add broader property-based, performance, failure-recovery, installer, security, and release tests.

## UI migration

Streamlit is a prototype delivery choice, not a permanent architectural dependency. If Feature 010 selects PySide6 or another UI, the existing core remains and only the presentation/application boundary changes.
