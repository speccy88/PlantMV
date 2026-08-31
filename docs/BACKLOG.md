# Backlog — Deferred Until Real Use Justifies It

This backlog is intentionally not an implementation plan.

## Highest likely value after P0

- freeze a selected baseline with exact input/configuration hashes;
- apply the baseline to a reporting period;
- calculate reference consumption, interval savings, CUSUM, and FSU;
- connect to PI Web API and cache reproducible extracts;
- add PCA and richer PLS score/loading views;
- add rolling-origin validation and coefficient-stability comparisons.

## Candidate model assistance

- guided suggestions when VIF or correlations are high;
- compare several PLS component counts;
- save up to three discussion candidates;
- Pareto comparison of prediction, simplicity, uncertainty, and stability;
- bounded candidate search with transparent provenance.

Automated filter optimization remains prohibited unless an explicit future specification creates safeguards against cherry-picking.

## Data and feature growth

- weekly and monthly aggregation;
- dynamic retention lags;
- categorical grade/recipe encodings;
- robust outlier flagging;
- unit validation with Pint;
- raw-event quality policies before aggregation;
- richer variable catalog and PI metadata.

## Professionalization

- project-schema migrations;
- structured logs and support bundles;
- large-dataset performance work;
- backup/recovery;
- security review;
- installer and signed releases;
- French/English localization;
- polished PySide6 or hardened web interface;
- user documentation and training material.

## Unnumbered ideas

Multi-user access, central databases, web services, organization-wide deployment, and commercial licensing remain unnumbered. They require a real customer or operational need before entering the roadmap.
