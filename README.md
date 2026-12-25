# PlantMV

[Open PlantMV in your browser](https://speccy88.github.io/PlantMV/) · [Illustrated browser guide](WEB.md) · [Compare two grades](https://speccy88.github.io/PlantMV/?groups=grade#compare) · [PCA biplot](https://speccy88.github.io/PlantMV/?groups=grade#pca)

PlantMV Web runs in English and French. Import CSV, Excel, Parquet or SQLite data, compare process trials, fit predictive models, monitor measurements and calculate energy baselines. Imported observations are processed locally. The public example contains simulated data.

To investigate an operating period, open **Trends & statistics**, select a highlight colour and drag over a time range. Choose **Open PCA scores** to find the same observations. Drag a rectangle or use **Lasso** to mark a cluster. Choose **Biplot** to overlay variable directions on the scores and inspect the same rows on the signal trends.

Choose **By category** to colour observations by grade or operating configuration. **Groups** lets you name or isolate a selection. In **Compare groups**, select a reference and comparison, then click a ranked difference to inspect the two distributions. The [browser guide](WEB.md#compare-two-groups-of-observations) explains how to interpret the results.

![Linked PCA scores and process trends in PlantMV Web](docs/web/selection.png)

The browser application lives in [web](web/). Its [tests](web-tests/) and documentation stay in the source branch. GitHub Pages serves only the browser files from `gh-pages`.

---

# Plant Energy Modeler — Progressive Spec Kit Package

This repository specifies a local Python application for building and comparing industrial energy baseline models from plant process data.

The immediate objective is practical:

> Load a real mill dataset, prepare hourly or daily energy data, build credible OLS and PLS candidates, compare them on the same observations, and save the work.

The project is intentionally **production-shaped but not production-complete**. Its numerical core is kept separate from the prototype interface so that it can be hardened later without forcing a rewrite.

## Site-wide research handoff — 2026-10-05

The [French research dossier](research/site_entier_2026-10-05/README.md) preserves the
site-wide 2025 baseline study, executable scripts, findings, limitations, and replay
checks. It is independent of the application. Plant observations remain in a separate
private archive; the dossier explains how to import and verify it locally.

## Process analysis exercises

The **Exercices de formation** sidebar link opens a separate window for the tutorials and a temporary training workspace. Each exercise identifies its source and opens the appropriate analysis. The French guide covers the course workbooks, PCA diagnostics, predictive modeling and observation-level monitoring formulas. Predictive modeling and monitoring have dedicated project workspaces. The predictive guide covers soft sensors, forecasts, energy baselines and performance tracking. Monitoring provides formulas, PCA parameters and calibration limits for use outside PlantMV. The illustrated boiler exercise shows how to remove observations, mask individual measurements, and reproduce a PCA at a chosen preparation step. [Guide des exercices](docs/EXERCICES_FORMATION.md)

The **Diagnostics ACP** sheet links calibrated T² and SPE limits, individual measurements, reconstruction, time episodes and group comparisons. A synthetic exercise in the training workspace includes a separate training sample, threshold calibration, validation and investigation sample. [Guide des diagnostics ACP et des méthodes](docs/DIAGNOSTICS_ACP.md)

## Installation

Install Git and `uv` on your computer. On Windows, you can install `uv` from PowerShell with
WinGet. Reopen PowerShell afterward so it can find the new command. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
winget install --id astral-sh.uv -e
```

### First installation and launch

Run these commands in PowerShell on Windows or in a terminal on macOS or Linux.

```bash
git clone https://github.com/speccy88/PlantMV.git
cd PlantMV
uv sync --locked --python 3.12 --extra ui
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

`uv sync` installs Python 3.12 if needed, creates `.venv`, and installs the interface dependencies
from `uv.lock`. `uv run` uses `.venv` automatically. Keep the terminal open while you use the app.
[Open PlantMV in your browser](http://127.0.0.1:8501)

### Install the optional prediction models

From the PlantMV directory, use this synchronization command to install XGBoost, the PyTorch GRU and the Hugging Face Chronos runtime together with the interface.

```bash
uv sync --locked --python 3.12 --extra ui --extra xgboost --extra huggingface
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

For the GRU alone, use `--extra ui --extra torch`. For XGBoost alone, use `--extra ui --extra xgboost`. PlantMV loads PyTorch and Chronos when the selected method needs them. Both base Chronos and fine-tuning start from the pinned weights in the local cache. **Télécharger Chronos depuis Hugging Face** explicitly fetches those weights if needed. Training and forecasting use the measurements on the computer running PlantMV.

Pour ajouter Granite TTM R2 avec Python 3.12, utilisez `uv sync --locked --python 3.12 --extra ui --extra ttm`. Le module TTM prend également en charge Python 3.13. Dans **Modélisation prédictive → Prévision chronologique**, **Télécharger TTM depuis Hugging Face** récupère les poids IBM 512-96 en cache local. Avec l’option `huggingface`, **Télécharger Chronos-Bolt depuis Hugging Face** récupère séparément les poids de Chronos-Bolt Tiny, qui prévoit la médiane aux horizons de 1 à 64 pas. Conservez les options voulues à chaque synchronisation et lancez PlantMV avec `uv run --no-sync streamlit run app.py`.

Pour installer ensemble l’interface, Granite, Chronos, le GRU PyTorch et XGBoost dans le dossier du projet, utilisez cette commande.

```shell
uv sync --locked --python 3.12 --extra ui --extra ttm --extra huggingface --extra xgboost
```

### Install Kumo Tabular for numerical predictions

Install the optional SDM runtime with the interface. Include any other extras you already use in this command.

```bash
uv sync --locked --python 3.12 --extra ui --extra kumo
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

In **Modélisation prédictive → Estimer une mesure actuelle**, choose **Évaluer Kumo Tabular**. Start with the Small regression model. Clicking **Évaluer Kumo sur les observations** downloads that size’s public weights on first use. Each prediction uses previously measured examples as context. The numerical target from each validation row is reserved for scoring. The weights come from Hugging Face under OpenMDW-1.1. Inference uses PyTorch on the machine running PlantMV. The locked Windows and Linux environments install CPU PyTorch. On a Windows Ryzen AI laptop, choose CPU. The CUDA option runs on a compatible NVIDIA GPU when PlantMV is launched in an environment that has a CUDA-enabled PyTorch build and driver. [NVIDIA installation guide](https://docs.nvidia.com/sdgm/structured-data-models/installation) · [Kumo weights and license](https://huggingface.co/nvidia/Kumo-Tabular)

To try Kumo Small on the laptop’s Radeon GPU, install the experimental DirectML option in the Windows x64 environment that runs PlantMV.

```powershell
uv sync --locked --python 3.12 --extra ui --extra kumo-directml
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

Select **Small → GPU Windows (DirectML, expérimental)**. The first DirectML evaluation downloads a separate community ONNX conversion of the Small regressor (about 120 MB). SDM prepares the inputs on the CPU. ONNX Runtime must assign part of the neural network to DirectML for PlantMV to report a DirectML result. Compare the error and elapsed time against CPU on the same data. The Ryzen GPU path requires compatible DirectX 12 hardware and drivers. [Pinned ONNX model card](https://huggingface.co/mrfakename/Kumo-Tabular-ONNX/tree/0727174f9d3eeccc33845b1a57e4717b3dab926d) · [ONNX Runtime DirectML requirements](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)

For a fitted OLS, Ridge or PLS soft sensor, PlantMV also offers browser inference on a batch of observations. To apply a saved sensor on a new dataset, open **Utiliser un capteur logiciel enregistré**, choose **Exécuter les prédictions sur → Navigateur** and select or import the sensor. Edge can use an available WebGPU adapter or WebNN backend for that calculation. For a Ryzen AI laptop, try **Calculer avec WebNN** and check NPU activity in Windows Task Manager during the run. WebNN device selection depends on Edge and the drivers. [Predictive modeling tutorial](docs/PROTOTYPE_WALKTHROUGH.md#régression-tabulaire-et-prévision-de-séries-temporelles)

### Update an existing installation

Run these commands from the `PlantMV` folder to update the local copy and start the app. Include the extras you use in **every** `uv sync` command, including updates. Then launch with `uv run --no-sync` to use those installed packages.

```bash
git switch main
git pull --ff-only origin main
uv sync --locked --python 3.12 --extra ui
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

### Create or reopen a project

On the welcome screen, choose **Nouveau**. In the **Nouveau projet** dialog, enter a name under
**Nom du projet** and click **Créer**. PlantMV stores the project under `projects/` in the
installation directory. To resume work, click **Ouvrir**, select a name in **Projet à ouvrir**
and click **Ouvrir le projet**.

Use **Bibliothèque de données → Valider et importer dans data** to validate a CSV, XLSX, Parquet or SQLite file. Then choose it under **Source du projet**. Projects reference the file in `PlantMV/data/`. Importing identical content again reuses the existing file. Each project stores its own analysis settings and preparation results. If validation fails, PlantMV reports the cause. **Fichiers à corriger dans data** explains why a file placed directly in the directory is unavailable.

A project can contain several named process analyses. They all use the project’s active data source. For example,
one analysis can track steam production and another can examine SO₂ emissions from the same boiler
workbook. In **Analyse multivariée**, open **Analyses du projet → Nouvelle analyse** to choose all variables or a subset.
Select an analysis card in **Analyses du projet** to return to its variables, groups and filters. The current card is marked **Active**.

A new analysis opens with an empty primary sheet. **Composer la feuille** shows the full checklist of
charts, tables and analyses to display on the active sheet. Apply the selection with **Appliquer à la feuille**. **Élément à modifier** lists only displayed items. Use **Ordre et disposition** to reorder or
duplicate an item, or place two items side by side. Use **Dans cette feuille** in the sidebar to jump to an item.
Each instance has its own display settings, so two score plots can show the same observations by group and by
measurement value. The sheets share the groups and display filters of their analysis.
[Guide des feuilles](docs/PROTOTYPE_WALKTHROUGH.md#organiser-les-feuilles-de-travail-dune-analyse)

In **Grille des variables**, choose **Organisation de la grille → Personnalisée** to select which charts
are visible and which measurements appear together. Each chart can use one shared Y scale or a separate
scale per curve, with its own color and axis limits.
[Guide de la grille temporelle](docs/PROTOTYPE_WALKTHROUGH.md#choisir-les-graphiques-et-les-courbes-dune-grille-temporelle)

For example, a group selected in a time chart can also be compared in a box plot or PCA scores.
When selected observations already belong to a group, **Sélection et groupes** lets you move
them to the target group or keep their existing memberships and add the target group.
[Guide des groupes](docs/PROTOTYPE_WALKTHROUGH.md#groupes-et-filtres-communs-aux-vues-dune-analyse)

Choose **Prétraitement** under **Espace de l’analyse** to remove observations or mask cells (**Rognage**),
smooth a measurement (**Lissage**) or apply **Autres transformations**. Preview an EWMA, moving mean or
moving median against its input before saving it. Use **Revenir à la feuille** to see the prepared data.
In a sheet, **Filtres d’affichage de l’analyse** controls which observations are visible across the analysis.

In the **Modélisation prédictive** workspace, choose **Estimer une mesure actuelle** to compare OLS, Ridge and XGBoost on the same chronological holdout. Choose **Prévision chronologique** to test persistence, a PyTorch GRU, the pretrained Chronos model and **Chronos T5 Tiny ajusté** on later observations. Fine-tuning updates the pretrained weights using earlier observations. Compare MAE and RMSE for each horizon on the same forecast origins. **Ajuster et prévoir après la dernière observation** then fits from the pretrained weights on the available history and produces forecasts beyond the last measurement. Save that fit in the analysis to reuse its weights for future forecasts on compatible measurements. The French tutorial includes a worked distillation example and installation commands for the optional models. [Guide de la modélisation prédictive](docs/PROTOTYPE_WALKTHROUGH.md#régression-tabulaire-et-prévision-de-séries-temporelles)

Dans **Fonctions de PlantMV**, quatre rubriques détaillent ces parcours sur des données simulées.

- Comparez la persistance saisonnière, les régressions sur retards et Granite TTM sur les mêmes départs. [Prévisions et Granite TTM](docs/PROTOTYPE_WALKTHROUGH.md#prévisions-saisonnières-régressions-sur-retards-et-granite-ttm)
- Vérifiez si les historiques de charge ou d’autres variables améliorent les prévisions, en tenant compte du délai de publication. [Historiques du procédé](docs/PROTOTYPE_WALKTHROUGH.md#prévoir-une-cible-à-partir-des-mesures-du-procédé)
- Suivez les écarts entre les mesures d’un équipement et sa référence saine au même régime. [Référence de fonctionnement sain](docs/PROTOTYPE_WALKTHROUGH.md#surveiller-les-écarts-à-une-référence-de-fonctionnement-sain)
- Masquez un capteur pendant des coupures simulées et mesurez l’erreur de reconstitution. [Reconstitution d’un capteur](docs/PROTOTYPE_WALKTHROUGH.md#reconstituer-un-capteur-pendant-une-panne-simulée)

In a **Corrélations** sheet, choose **Toutes les variables du projet** to compare every numeric
measurement in the active source worksheet, even if the analysis uses only a few variables.
Select a matrix cell to see its scatter plot, Pearson coefficient and number of valid pairs.
Choose **Par variable de référence** to rank correlations against one measurement. Click a bar
to inspect its paired observations. [Guide illustré](docs/PROTOTYPE_WALKTHROUGH.md#corrélations-par-variable-de-référence)

The sidebar’s **Espace de travail** control offers **Analyse multivariée** and **Analyse énergétique**.
In **Analyse énergétique**, use **Données et préparation** to select and prepare the project source, **Modèles OLS et PLS** to fit models, and **Résultats et export** to compare and export them.
[Guide de prise en main](docs/PROTOTYPE_WALKTHROUGH.md)

To test a frozen energy model, open **Analyse énergétique → Modèle énergétique figé** and import the
original R4 ZIP. Choose the reference or follow-up period, inspect the retained days and compare
the recalculated follow-up savings with the archived results. [Tutoriel en français](docs/TUTORIEL_MODELE_ENERGETIQUE.md)

### Exercise data

Choose a course workbook or `SimulationDB.db` from **Source du projet**. For SQLite, select a table or configure a time range and variables under **Extraction temporelle**. The project keeps the extracted observations under `sqlite/extracts/` and reads the shared database in read-only mode. [Guide des exercices](docs/EXERCICES_FORMATION.md)

## Current implementation status

**P0 version 0.1.0 is implemented through Feature 004.** The repository contains the tested
preparation, structured-feature/filter, and paired OLS/PLS core plus a French-first Streamlit
workbench. The interface saves inspectable JSON/Parquet projects, keeps an append-only named-run
history, compares candidates from saved artifacts without refitting, and exports self-contained HTML
and XLSX reports.

Install the development dependencies and run the repository checks.

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
```

Run the sanitized 4 MW × 1 hour example:

```bash
uv run python -m plant_energy_modeler.cli prepare \
  --config examples/preparation.example.json \
  --output projects/example/prepared
```

Expected terminal result:

```text
Prepared 1 hourly period(s).
Energy: 4 MWh; incomplete: 0; warnings: 0.
```

The output directory contains `prepared_data.parquet`, `quality_summary.json`, and
`preparation_manifest.json`. The manifest can be used as `--config` to reproduce the preparation
while the fingerprinted source remains available and unchanged.

Run the Feature 002 example after the preparation example has created its Parquet file:

```bash
uv run python - <<'PY'
from pathlib import Path

from plant_energy_modeler.project import run_feature_pipeline
from plant_energy_modeler.recipes import load_feature_recipe, load_filter_recipe

features = load_feature_recipe(Path("examples/features.example.json"))
filters = load_filter_recipe(Path("examples/filters.example.json"))
run = run_feature_pipeline(features, filters, Path("projects/example/features"))
print(f"Included {int(run.included_rows['included'].sum())} of {len(run.included_rows)} rows")
PY
```

This writes exactly `feature_recipe.json`, `filter_recipe.json`, `prepared_features.parquet`, and
`included_rows.parquet`. Feature formulas are closed structured recipes—add, subtract, multiply,
divide, fixed lag, and trailing rolling mean—not arbitrary Python expressions. IQR and sample-SD
flags are previews until a separate, reasoned exclusion filter is activated.

Run Feature 003 against a model-ready Feature 002 output by saving a recipe like
`examples/model.example.json`, replacing its paths, columns, and split cutoff with the intended
project values, then running:

```bash
uv run python - <<'PY'
from pathlib import Path

from plant_energy_modeler.model_config import load_model_recipe
from plant_energy_modeler.project import run_model_pipeline

recipe = load_model_recipe(Path("examples/model.example.json"))
run = run_model_pipeline(recipe, Path("projects/model-ready/model-run"))
for row in run.comparison:
    print(row.method, row.period, row.rmse_prediction, row.cv_rmse_prediction_pct)
PY
```

The recipe defaults to at most five model terms, requires a later chronological validation period,
and fits both methods on the same included and complete observations. It writes `model_run.json`, an
auditable row mask, separate prediction/residual tables, and PLS term/score/component tables. A saved
run is replayed with `replay_model_run(Path(".../model_run.json"))`: the upstream Feature 002
recipes, audits, and UTC-keyed tables are reproduced first, then the refit manifest and all six
Parquet artifacts are checked against the saved run before any replay output is written.

## The stop point that matters

**WORKING PROTOTYPE COMPLETE AFTER FEATURE 004**

Features 001–004 form milestone **P0 — Working Prototype**. Version 0.1.0 has reached that stop gate;
development now stops unless Fred explicitly authorizes a later feature after real prototype use.

| Step | Milestone | Feature | Outcome |
| ---: | --- | --- | --- |
| 001 | P0 | Data and energy foundation | Import data and correctly create hourly/daily energy tables |
| 002 | P0 | Features and filtering | Create simple process features and auditable row filters |
| 003 | P0 | OLS and PLS modeling | Fit and fairly compare both linear methods |
| 004 | P0 | Streamlit workbench | Use the complete workflow through a local GUI |
| 005 | P1 | Reproducible model runs | Freeze runs, hash inputs, and migrate project schemas |
| 006 | P1 | M&V savings application | Apply a baseline, calculate savings, CUSUM, and FSU |
| 007 | P1 | Advanced exploration and validation | Add PCA/PLS exploration and stronger time validation |
| 008 | P1 | PI Web API integration | Retrieve and cache historian data directly |
| 009 | P2 | Reliability and test hardening | Expand testing, recovery, logging, and performance work |
| 010 | P2 | Product packaging and professional UX | Package and release a professional product if justified |

Features 005–010 are optional future briefs, not commitments.

## OLS and PLS decision

OLS and PLS are both first-class linear modeling options.

Direct stakeholder guidance from Jeffrey Byrns, ing., CEM, CMVP, Hydro-Québec, is that the choice depends on the variables and their multicollinearity, and that PLS is often more robust with industrial variables. This guidance supports implementing both methods and comparing them fairly. It is **not** treated as a published Hydro-Québec rule or as formal approval of a particular PLS significance test.

The application therefore:

- calculates conventional coefficient inference for OLS;
- calculates PLS coefficients, latent-component information, VIP, and prediction metrics;
- does not fabricate OLS-style t-statistics or p-values for PLS;
- records formal Hydro-Québec treatment of PLS significance as an open decision.

See `docs/stakeholder-guidance.md` and `docs/statistical-contract.md`.

## Prototype architecture

```text
Streamlit prototype UI
          ↓
Small application functions
          ↓
Reusable Python modeling core
          ↓
JSON project configuration + Parquet data
```

The modeling core must not import Streamlit. The same core can later support PySide6, notebooks, a CLI, or an API.

## How to use this package

1. Read `.specify/memory/constitution.md`.
2. Read `docs/ROADMAP.md` and `docs/PROTOTYPE_DEFINITION_OF_DONE.md`.
3. Inspect the accepted handoffs for Features 001 through 004.
4. Continue in numerical order; plan and verify each active feature before the next.
5. Continue only through Feature 004 for P0.
6. Stop and use the prototype on real M&V work.

A copy-paste implementation sequence is in `docs/IMPLEMENTATION_SEQUENCE.md`.

## Specification status

- Features 001 through 004 have implementation artifacts, accepted checklists, and handoffs.
- Feature 004 supplies the local no-code workbench, project history, saved-candidate views, and both
  report formats required by the P0 Definition of Done.
- Features 005–010 are short future briefs only.

## Package contents

- `.specify/memory/constitution.md` — governing principles and scope gates
- `docs/PRODUCT_VISION.md` — product purpose and long-term direction
- `docs/ROADMAP.md` — numbered milestones and authorization gates
- `docs/PROTOTYPE_DEFINITION_OF_DONE.md` — exact P0 stop criteria
- `docs/ARCHITECTURE_GUARDRAILS.md` — rules that preserve a professional path without overengineering
- `docs/IMPLEMENTATION_SEQUENCE.md` — prompts for implementing Steps 001–004
- `docs/SPEC_KIT_USAGE.md` — repository initialization and active-feature workflow
- `docs/statistical-contract.md` — OLS/PLS and Hydro-Québec statistical policy
- `docs/OPEN_DECISIONS.md` — unresolved engineering and Hydro-Québec questions
- `specs/001-*` through `specs/010-*` — sequential feature definitions
- `schemas/project-v0.1.schema.json` — readable prototype project schema
- `CHANGELOG_REVISION.md` — changes from the original all-in-one package
- `REVIEW_SUMMARY.md` — package consistency and remaining limitations

## Explicit prototype exclusions

P0 does not include direct PI Web API connectivity, automated model searches, interactive PCA, rolling-origin validation, bootstrap PLS inference, CUSUM/FSU savings application, a database, authentication, an installer, or enterprise audit infrastructure.

Those capabilities remain possible later because the core, configuration, and data pipeline are separated cleanly from the UI.
