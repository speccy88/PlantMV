# Revision Changelog

## 2026-12-08 — Diagnostics ACP et investigations multivariées

- **Référence et limites.** Séparation explicite entre apprentissage, calibration, validation et observations à analyser. Les seuils numériques et les ensembles sont conservés avec le modèle et réutilisables en surveillance. Les anciens enregistrements ACP restent lisibles.
- **T² et SPE.** Explications géométriques et pratiques, diagramme à quatre régions sélectionnables, ratios aux limites, représentation logarithmique incluant le zéro, distributions empiriques et comparaison des taux par seuil. L’évaluation peut employer des événements étiquetés fournis par l’utilisateur.
- **Investigation d’une observation ou d’un groupe.** Inspecteur relié aux feuilles, mesures et métadonnées de la source, contributions quadratiques, contributions signées et aux scores, Pareto, classements par valeur ou variation et comparaison de profils.
- **Reconstruction des mesures.** Comparaison entre reconstruction classique et estimation avec une variable masquée, contrôle d’identifiabilité et mesures d’erreur sur la validation indépendante.
- **Projections et validation.** Cercle des corrélations, qualité de représentation, biplot avec conventions d’échelle explicites, synthèse et nommage des axes, rang et conditionnement, validation chronologique ou par lot et comparaison du nombre de composantes retenues. La reconstruction numérique à rang plein évite les alarmes SPE dues à l’arrondi.
- **Épisodes et dérives.** Regroupement selon la continuité des observations et des campagnes, seuils d’avertissement et d’alarme, carte des contributions avec sélection, courbes de dérive, corrélations mobiles et retards autour d’un événement.
- **Conditions et régimes.** Comparaisons de groupes, distributions et effets standardisés, voisins historiques sous contraintes, K-means, Ward et DBSCAN, comparaison selon les performances, références bornées et ACP dynamique. Comparaison supervisée de PLS, OLS, PCR et Ridge sur les mêmes observations.
- **Traçabilité.** Navigation par objectif, sélection partagée, dossiers d’investigation par analyse, rapports HTML consultables hors ligne et export des mesures, seuils, scores, reconstructions et contributions en CSV. Les commentaires, conclusions et graphiques joints font partie de l’archive.
- **Formation et contrôle.** Tutoriel français avec jeu synthétique reproductible, extension de l’exercice des plaquettes, sept captures de l’application et fiches techniques accessibles depuis les diagnostics. [Guide des méthodes](docs/DIAGNOSTICS_ACP.md) · [Résultats de validation et limites](docs/VALIDATION_DIAGNOSTICS_ACP.md)

## 2.0.0 — Progressive prototype-to-product restructuring

This revision replaces the original all-in-one `001-energy-model-workbench` package with a numbered, gated roadmap.

### Product scope

- Defined P0, P1, and P2 milestones.
- Established **WORKING PROTOTYPE COMPLETE AFTER FEATURE 004**.
- Reduced immediate work to four bounded features.
- Converted professional capabilities into optional future briefs instead of current implementation tasks.
- Added an explicit authorization and stop workflow.

### Architecture

- Replaced the P0 PySide6 requirement with a simpler Streamlit prototype.
- Preserved a UI-independent Python core so PySide6 or another interface remains possible later.
- Removed P0 requirements for DuckDB, installer packaging, plug-in architecture, authentication, and enterprise audit infrastructure.
- Retained versioned JSON configuration and Parquet data as inexpensive future-proofing measures.

### OLS and PLS

- Promoted PLS from exploratory-only status to a first-class linear regression method.
- Added direct stakeholder guidance from Jeffrey Byrns, Hydro-Québec, concerning multicollinearity and industrial robustness.
- Preserved OLS inference requirements.
- Explicitly prohibited invented OLS-style t-statistics and p-values for PLS.
- Added a formal open decision concerning Hydro-Québec’s accepted PLS significance and CV(RMSE) methodology.
- Required fair OLS/PLS comparison on identical rows, variables, and chronological split.

### Statistical contract

- Corrected malformed LaTeX/control characters in beta and rho expressions.
- Distinguished shared prediction RMSE from OLS regression/Hydro-Québec-oriented CV(RMSE).
- Confirmed the simplified FSU equations from the supplied Hydro-Québec guide:
  - monthly: `0.73783 × CV(RMSE) / F`;
  - daily: `0.12052 × CV(RMSE) / F`.
- Marked FSU and CUSUM as known but deferred to Feature 006.
- Preserved the guide’s strict thresholds and separated them from advisory VIF/DW displays.

### Data and time

- Added explicit target semantics for interval-average power, instantaneous samples, and interval energy.
- Added IANA time-zone and configurable plant-day boundary concepts.
- Required actual-duration integration and DST tests for 23-hour and 25-hour days.
- Removed fixed UTC−5 assumptions.

### Specification organization

- Added complete Feature 001 specification, plan, data model, checklist, and 27-task implementation list.
- Added bounded specifications and acceptance checklists for Features 002–004.
- Added future briefs for Features 005–010 without implementation tasks.
- Added product vision, roadmap, prototype definition of done, architecture guardrails, implementation sequence, backlog, open decisions, stakeholder guidance, and migration notes.
- Added a readable project JSON schema and example configuration.
