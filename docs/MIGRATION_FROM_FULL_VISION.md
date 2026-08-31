# Migration from the Original Full-Vision Package

## Why the structure changed

The original package placed ingestion, feature engineering, filtering, OLS, PCA, PLS, PI integration, candidate search, GUI workspaces, reporting, packaging, and hardening inside one large Feature 001 with about one hundred tasks.

That structure was comprehensive but difficult for one engineer to understand, sequence, and maintain.

## What was preserved

- Hydro-Québec statistical requirements and source ledger;
- careful power/energy and DST treatment;
- safe feature engineering;
- auditable filtering principles;
- model reproducibility direction;
- PCA/PLS visualization ideas;
- PI Web API reuse ideas;
- professional hardening possibilities;
- separation of core calculations from UI.

## What changed

| Original area | New location |
| --- | --- |
| data ingestion and energy integration | Feature 001 |
| features and filters | Feature 002 |
| OLS and PLS models | Feature 003 |
| first usable GUI and exports | Feature 004 |
| immutable manifests and migrations | Feature 005 |
| CUSUM/FSU/savings application | Feature 006 |
| PCA, rich PLS views, advanced validation | Feature 007 |
| PI Web API | Feature 008 |
| comprehensive test/reliability work | Feature 009 |
| installer and professional UX | Feature 010 |

## Method change

The original package treated OLS as the only initial official engine and PLS mostly as exploration. This revision treats OLS and PLS as peer modeling methods based on direct stakeholder guidance, while retaining an explicit open question about formal Hydro-Québec PLS inference requirements.

## Implementation change

The original package selected PySide6 for the first application. P0 now uses Streamlit to deliver useful functionality sooner. The core remains UI-independent so this decision does not prevent a later desktop product.

## Historical package role

The original broad package remains useful as product-vision evidence. It should not be used as the active implementation backlog.
