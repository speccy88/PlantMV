# PlantMV user guide

PlantMV is a local application for analysing industrial process data, estimating energy baselines, comparing operating trials and investigating sensor behaviour. This guide uses the French labels shown in the application. All screenshots and the two training projects use generated observations. The [worked mill studies](#worked-mill-studies) run on local files held by the data owner.

| I want to… | Start here | Result |
|---|---|---|
| Install PlantMV or practise offline | [Installation and examples](#installation-and-examples) | A project you can reopen |
| Load, organise and check a dataset | [Projects and data](#projects-and-data) | A documented analysis with stable observation IDs |
| Compare time series, distributions and groups | [Worksheets](#worksheets) | Linked charts and group summaries |
| Align signals and investigate data quality | [Preprocessing](#preprocessing) | A sequence of reviewable transformations |
| Compare raw, rank and partial correlations | [Statistical studies](#statistical-studies) | Common observations, coefficients and residuals |
| Evaluate a refiner trial or grade change | [Operating trials](#operating-trials) | Effects and uncertainty in physical units |
| Count false alarms or predict a confirmed fault | [Events and alarms](#events-and-alarms) | Episodes, lead times and later performance |
| Diagnose a process excursion | [Principal component analysis](#principal-component-analysis) | Sensor coverage, contributions and an investigation report |
| Estimate a measurement or forecast a signal | [Predictive modelling](#predictive-modelling) | A model or predictions on later data |
| Reproduce indicator calculations | [Monitoring](#monitoring) | A formula and its input requirements |
| Build and audit an energy baseline | [Energy analysis](#energy-analysis) | Comparable OLS and PLS candidates, HTML and Excel |
| Diagnose unstable coefficients or unusual days | [Regression diagnostics](#regression-diagnostics) | Influence, sensitivity, predictor blocks and residual diagnostics |
| Apply an existing equation | [Frozen energy model](#frozen-energy-model) | Reference and follow-up reconciliation |
| Reproduce the 2025 cases | [Worked mill studies](#worked-mill-studies) | Private, locally calculated results |
| Recover, automate or test a project | [Operations and troubleshooting](#operations-and-troubleshooting) | Reproducible local runs |

## Installation and examples

1. Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Windows users can install uv with `winget install --id astral-sh.uv -e`, then reopen PowerShell.
2. Clone the repository and run the following from its root. Use the branch containing this guide. For an existing checkout, switch to that branch and pull with `git pull --ff-only` before synchronising.
3. Leave the terminal open and visit [PlantMV on this computer](http://127.0.0.1:8501). Stop the server with Ctrl+C.

```sh
git clone https://github.com/speccy88/PlantMV.git
cd PlantMV
git switch feat/statistical-studies-guide
uv sync --locked --python 3.12 --extra ui
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

### Generate two training examples

Run these commands in a second terminal in the PlantMV directory. Use a fresh project name if the energy example already exists.

```sh
uv run --no-sync python examples/essais_procede.py
uv run --no-sync python -c "from pathlib import Path; from plant_energy_modeler.workbench import run_sanitized_walkthrough; run_sanitized_walkthrough(Path('projects/ExempleOLS').resolve())"
```

- **Campagnes** uses `essais_procede.csv`. Create this project and import the file as described below. It contains 64 campaigns, each with 24 readings spaced 15 minutes apart. The examples use all 1,536 rows unless stated otherwise.
- **ExempleOLS** opens directly through **Ouvrir**. It includes the source, preparation, flags, filters and a saved OLS/PLS comparison. Screenshots labelled **Bilan** show this same training run.
- **Exercices de formation** opens a separate tutorial window. Choose **Fonctions de PlantMV** for individual procedures or **Formation EXPLORE dans PlantMV** for the [course exercises](docs/EXERCICES_FORMATION.md). These cover the boiler, turbine, SO₂, flotation, digester, silicon and polymer examples. Supply your own course files when requested. Move any work you intend to keep into a normal project before closing a temporary workshop.

## Projects and data

1. Click **Nouveau**, enter a unique **Nom du projet** such as `Campagnes`, and click **Créer**. To resume, choose **Ouvrir → Projet à ouvrir → Ouvrir le projet**.
2. Expand **Bibliothèque de données**, select the CSV, XLSX, Parquet or SQLite source and click **Valider et importer dans data**. For rejected files, open **Fichiers à corriger dans data**. Check that an apparent timestamp or meter reading has the correct storage type.
3. Select **Analyse multivariée** in the sidebar. Choose **Source du projet**. If a source is already active, open **Changer la source du projet**. For Excel, choose the worksheet containing the observations. For SQLite, select a table and **Utiliser cette table**, or select an extraction, the signals, time range, reading method and timestamp position. Check the resulting time grid.
4. Confirm the filename and analysis name above the worksheet. New sheets may start empty. Open **Composer la feuille** and choose at least one display.
5. To compare different questions on the same source, expand **Analyses du projet → Nouvelle analyse**. Choose all variables or **Choisir les variables**, select the required columns, name the analysis and click **Créer l’analyse**. Use **Enregistrer les variables** to update the selection. Switch analyses and check that the expected groups and preparation steps return.

![Project navigation and worksheet composer](docs/images/guide/01-projet.png)

![Analysis selector for a shared source](docs/images/guide/27-analyses.png)

A project references its library source. Back up the source and project together. By default, datasets are under `data/` and projects under `projects/`. Set `PLANTMV_DATA_DIR` and `PLANTMV_PROJECTS_DIR` before launch to use other private directories. Set `PLANTMV_PROJECT_PATH` to the project to open on startup. Keep plant files, project folders, exports and credentials outside version control.

## Worksheets

1. Under **Feuilles**, click **Nouvelle feuille**, choose the type, edit the proposed name and press **Créer la feuille**. Use **Feuille active** to switch.
2. In **Composer la feuille**, select panels and click **Appliquer à la feuille**. Hover over a question mark to see what a panel calculates.
3. Under **Ordre et disposition**, select an element. Use **Dupliquer** to compare settings, **Monter** or **Descendre** to reorder and **Placer à côté de l’élément précédent** for a side-by-side comparison. Save the settings.
4. Set **Données à afficher** to **Brutes**, an intermediate step or **Préparées**. Check the source, preparation and display counts before reading any chart.

### Inspect values and distributions

| Panel | Procedure | What to check |
|---|---|---|
| Catalogue des variables | Open the catalogue, find the signal and inspect its type and metadata. | Numeric measurements, codes, units and missing values |
| Tableau des données | Locate an observation, inspect its neighbours and compare with the source. | Quality messages, timestamps and unexpected zeros |
| Synthèse de l’analyse | Review source and prepared counts, then expand the measurement chart. | The effect of masking cells versus deleting rows |
| Statistiques de toutes les variables | Choose the measures, scope and date range. Compare the counts before the means or quantiles. | Variables can have different denominators |
| Statistiques par groupe | Create groups, select the measures and compare the same units over comparable operating windows. | Unequal size and overlap |
| Distribution | Choose one measure and inspect its histogram. Change the grouping or interval and check whether the shape persists. | Skew, multiple operating regimes and rounding |
| Diagrammes de quartiles | Select measures, display individual points and compare categories or groups. | An isolated point deserves a source check |
| Nuage de points X/Y | Set X and Y, enable **Afficher la droite de régression**, select a cluster and inspect its dates. | Curvature, slope units, residual spread and restricted ranges |

### Time series and linked selections

1. Add **Grille des variables**. In **Variables et horodatage**, use `period_start_utc` for time and choose `charge`, `kwh_t` and `vibration`. Use **Points** for individual observations or **Courbes** for trends.
2. Select automatic or custom organisation. Change grid sorting or page. Drag over the time preview or open **Saisir les dates et heures**. Adjust **Bornes Y** only if the displayed range remains meaningful.
3. Click **Ouvrir le détail** on a signal for a single time trace. Use **Superposition de variables** for signals with compatible units. Keep separate axes or panels when units differ.
4. Select a time interval or a set of points. In **Sélection et groupes**, name the group, choose its marker and save it. Open a scatter plot or score plot and check the same observations. To edit a group, select it and update membership or appearance. Check downstream comparisons before deleting it.
5. Under **Filtres d’affichage de l’analyse**, restrict visible groups or values. Clear the selection and filters to restore the full view. A display filter affects the statistical studies. Energy candidates use their own saved exclusion recipe.

![Time grid with linked observations](docs/images/guide/10-series.png)

![Group membership and marker controls](docs/images/guide/28-groupes.png)

## Preprocessing

Open **Prétraitement**. Each saved step operates on the output of the previous step. Use **Historique des étapes** to verify the order and **Retirer la dernière étape** to undo the latest change.

![Preprocessing controls](docs/images/guide/09-preparation.png)

1. **Rognage**. Choose selection, group or **Bornes fixes**. Select the variable and limits, review **Données concernées** and record the reason. Remove a row when the entire observation is invalid. Mask an individual cell when only one measurement is affected. Verify which analyses lose the row when they require complete inputs.
2. **Lissage**. Choose the signal and window, compare the preview with the raw trace and save the step. Check peak attenuation and timing. For forward prediction, use only readings available at the prediction time.
3. **Autres transformations → Variable calculée**. Name the derived quantity, choose the operation and inputs, then inspect units and missing results. Compute a weighted fraction at the sampling interval before averaging it over a day.
4. **Remplacement de valeurs manquantes**. Inspect the gaps first, select the intended method and compare the recovered values to the original series. An interpolated value can depend on the future. Never interpret it as a measured reading.
5. **Décalage temporel**. Choose the variable, clock and minutes. A positive 60 places the 09:00 measurement at 10:00 if the matching timestamp exists. Inspect the lag diagnostic before interpreting a peak. Clock alignment alone cannot establish a process delay.
6. Return to **Feuilles**. Compare the same time span at the raw and prepared stages. Keep a holdout period out of any tuning decision. The energy outlier guard covers exclusion flags, not arbitrary upstream transformations.

## Statistical studies

### Choose the unit and document tags

1. Open **Analyse multivariée → Études statistiques → Guide**. Select the decision and the observation unit. The guide distinguishes successive measurements, independent campaigns and repeated observations. Use the suggested shortcut or select a tool directly.
2. Choose **Dictionnaire**, select a variable and enter its role, unit, source or formula, time basis, aggregation, availability and plausible bounds. Save each definition.
3. In the synthetic example, define `campagne` as **Identifiant**, `grade` as **Code**, `configuration` as **Intervention**, `charge` and `vibration` as **Mesure**, `kwh_t` as **Résultat** in kWh/t and `panne` as **Événement**. These roles keep declared codes out of quantitative study selectors. Review any historical settings separately.
4. Examine missing, invalid and out-of-bounds counts. The dictionary flags suspicious measurements without changing the source. A measured zero is distinct from a missing reading. Download the JSON dictionary. To reuse it, import it in the destination analysis, check the matching names and confirm the merge.

![Decision and observation unit](docs/images/guide/02-guide.png)

![Documenting specific energy and the time basis](docs/images/guide/03-dictionnaire.png)

### Compare raw, rank and adjusted associations

1. Use **Matrice de corrélations** for all numeric variables or a subset. Select a cell. The matrix uses finite observations for each pair. Grey cells have no defined coefficient. Expand the coefficient and count tables.
2. For many variables, add **Corrélations par variable de référence**, choose one reference and sort by signed or absolute association. Check the counts and the scatter plot before shortlisting an input.
3. Open **Spearman et corrélation partielle** on the selected pair, or use **Études statistiques → Corrélation**. For the training CSV, set X to `charge`, Y to `kwh_t` and **Variables de contrôle** to `vibration`. Clear the group and date filters.
4. The 1,536 common rows give Pearson −0.2749, Spearman −0.3188 and adjusted Pearson −0.2757. This generated control changes the result very little. For an actual process, justify why a control could affect both signals and precedes the effect being studied.
5. Compare the left plot with the right plot. The latter correlates residuals from two linear fits using the same controls and intercept. Tied values receive average ranks. If controls remove all variation or are redundant, review their definitions. Do not read serially related samples as independent trials.
6. Click **Archiver le résultat**. Open **Archives**, select the saved result and inspect its settings and population. This is a snapshot, independent of later changes. The JSON includes source IDs and the CSV contains point values and residuals. CSV IDs start at zero, while displayed row numbers start at one.

![Raw and residual scatter plots on the same rows](docs/images/guide/04-correlation.png)

## Operating trials

Use **Études statistiques → Essais et événements**. The unit of analysis is usually a run, campaign or matched pair. Duplicating historian readings must not increase the number of independent campaigns.

### Compare conditions

1. Select **Comparer des campagnes**. In the generated CSV, choose `configuration` as **Condition ou phase**, **Indépendant** as **Plan** and `campagne` as the identifier.
2. Put condition 0 first and 1 second. The primary contrast is the second condition minus the first. Choose the minimum worthwhile change before viewing the results.
3. Set the outcome to `kwh_t`, choose **Moyenne** and enter kWh/t. For a single measurement use **Une ligne**. For differing production totals use **Rapport des sommes** with interval kWh as the numerator and positive tonnes as the denominator. A mean of interval ratios weights short and long runs differently.
4. Toggle **Afficher les résultats**. The example has 32 campaigns per condition. The mean difference is about −8.29 kWh/t. Inspect **Conditions**, **Contrastes** and **Unités analysées**. Check the interval, missing cells and number of units before interpreting the change.
5. For repeated phases, choose **Apparié ou répété** and a stable ID linking the conditions. Check **Blocs incomplets**. A missing required reading removes its campaign-condition cell. A paired comparison requires a complete block.
6. For more than two conditions, append the other conditions after the primary contrast. Inspect the overall test before individual comparisons. **Tests de rangs** switches to rank tests. Pairwise p-values use the Holm correction. The reported 95% intervals describe individual mean differences.

![Campaign design and unit selection](docs/images/guide/05-campagnes.png)

| Design | Two conditions | Three or more | Rank alternative |
|---|---|---|---|
| Independent runs | Welch t test | Welch ANOVA | Mann–Whitney or Kruskal–Wallis |
| Same units in each condition | Paired t test | Repeated measures ANOVA with Greenhouse–Geisser correction | Signed-rank or Friedman |

Inspect the independence of the units, outliers, spread and the distribution of paired differences. A rank test can reflect differences in distribution shape. It does not always test a difference in medians.

### Compare configurations by grade and charge

1. Select **Ajuster par grade et charge**. Keep the same outcome, units and two configurations. Select `grade`. Run once without a load adjustment to inspect the grade-specific differences.
2. Enable **Ajuster sur la charge initiale** with `charge`. The covariate must be known before the intervention and constant within each campaign. Check **Couverture par grade**. PlantMV restricts the comparison to the shared range and estimates the contrast at its midpoint.
3. At the synthetic load of 53.5, the estimated differences are −22.00 kWh/t for grade 0 and +5.42 kWh/t for grade 1. The pooled change would hide the increase for grade 1. Inspect the individual intervals and **Interaction configuration × grade** before claiming that effects differ.
4. Test **Pentes distinctes par condition** when the relationship to load may differ. Check the observations near the target. Unsupported estimates are withheld. Review freeness, strength or reject rate as separate outcomes if the intervention can change them.
5. Archive the result or download the JSON. Keep the raw data and definitions private. A campaign comparison alone does not establish verified savings.

![Grade-specific effects, common support and intervals](docs/images/guide/06-grade.png)

## Events and alarms

### Validate an existing alarm

1. In **Essais et événements**, select **Valider des alarmes**. Choose `period_start_utc`, `campagne`, `panne` and `alarme`. Enter the source and definition of the confirmed event. For the training dataset, enter “Synthetic onsets from essais_procede.py”.
2. Use one row per timestamp, with 1 for a verified onset, 0 for confirmed absence and blank for an unknown state. A sustained alarm is a single episode. Do not use the alarm itself as the confirmed event.
3. Set **Cadence (min)** to 15 and **Horizon (pas)** to 2. An onset in the next 30 minutes is eligible. Gaps and campaign boundaries interrupt the history. Toggle **Afficher les résultats**.
4. Read **Épisodes**, **Événements** and **Couverture**. The first warning receives detection credit. Check repetitions, missed onsets and censored windows. The example has 39 detections, 29 misses and 121 false alarms over 352 covered hours, or about 0.344 false alarms per hour.
5. Compare lead time to the delay needed to intervene. Record the range of equipment states represented in the validation.

![Event counts and eligible observation time](docs/images/guide/07-alarmes.png)

### Predict a future event

1. Select **Prédire un événement**. Use the same verified onsets, clock, campaign and horizon. Select only `vibration` in the training example. Exclude inspection findings, future observations and predictors computed after the forecast time.
2. Set **Première campagne de validation** to 49. Preselect 0.15 as the illustrative threshold. Confirm the event source and enable results. A campaign must stay entirely on one side of the cutoff.
3. Check **Fenêtres par période**. In this example 1,056 training and 352 validation windows have known outcomes. Scaling and the regularised logistic model are fitted on the training period.
4. In **Prévisions en validation**, compare the Brier score against the constant training event rate. The example falls from about 0.0873 to 0.0833. Lower is better. Also check precision, recall, event prevalence, false alarms per covered hour and lead time. Overlapping windows can refer to one event.
5. Inspect **Étalonnage**, **Coefficients** and **Prévisions détaillées**. Compare average probabilities with observed frequencies. Check the direction and units of each odds ratio. If you tune the threshold after seeing validation, reserve new campaigns for final evaluation.

![Logistic validation and probability calibration](docs/images/guide/08-logistique.png)

## Principal component analysis

### Fit and interpret a reference

1. Create an **ACP** sheet for a quick projection or a **Diagnostics ACP** sheet for investigation. In a composed sheet add **Projection des observations (scores)**, **Projection des variables (loadings)** and **Résumé du modèle ACP (R² et Q²)**.
2. Open **Modèle ACP de la feuille**. Select continuous measurements at a consistent time basis. For the example keep only `charge`, `kwh_t` and `vibration`. Remove identifiers, grade numbers, flags and the fault label.
3. Start with two components. Use the included observations for the training illustration. For an operational study, use **Définir un ensemble par période ou catégorie** or groups to identify a healthy reference. Open **Ensembles de calibration, de validation et d’analyse**. Keep validation separate from fitting and threshold selection.
4. Click **Ajuster le modèle ACP**. Check complete rows and excluded measurements. Compare cumulative R² with masked cross-validation Q² across ranks. Raising R² alone does not establish that another component improves reconstruction.
5. Choose the score axes, colour by group or variable and select an unusual point. Follow the same row in its time series. Inspect the loading plot, correlation circle and squared representation quality before interpreting a short vector. Use the biplot to inspect directions. Axis sign changes do not change the fitted subspace.
6. Examine **Tableaux ACP** for centred and scaled measurements, covariance, eigenvalues, eigenvectors and scores. Save a named analysis in the project. Reopen it through **Bibliothèque des analyses ACP** to recover its reference and settings.

### Evaluate each sensor

1. Expand **Variance représentée par capteur** below the R² and Q² summary. Change **Composantes incluses dans le diagnostic**. The table shows the sum of squared correlations between each standardised tag and the retained components.
2. On all 1,536 training rows with the three example measurements and two components, `kwh_t` is the least represented at about 64.47%. The screenshot is exploratory. It has no independent validation.
3. Supply a held-out group for masked RMSE, measured-minus-estimated bias, valid pairs and indeterminate counts. Each sensor is hidden before it is estimated. A high percentage on the training set can coexist with poor masked predictions.
4. Click **Exporter la couverture CSV**. Changing the diagnostic rank leaves the fitted model and alarm limits intact. Recalibrate and validate before adopting a new operating rank.

![Per-sensor coverage and diagnostic rank](docs/images/guide/11-acp.png)

### Investigate an excursion

| Tool | How to use it | Interpretation |
|---|---|---|
| T² and SPE | Set a calibration sample and percentile or justified manual limits. Compare validation rates with reference rates. Select an excursion. | T² measures distance within modelled directions. SPE measures unexplained variation. |
| Contributions and inspector | Open the selected observation, rank contributors, inspect the signed deviation and compare with a neighbouring normal observation. | A large contribution locates a statistical deviation. Check the historian or inspection record for a cause. |
| Reconstruction | Select one tag. Compare ordinary reconstruction and masked estimates against the held-out reading. Inspect error and coverage. | A full-rank projection can reconstruct an input exactly while leaving its masked estimate undefined. |
| Groups and regimes | Select non-overlapping conditions, compare profiles, inspect nearby historical points and evaluate the same measurements on validation. | Check operating support, sample size and whether the regimes share the same sensors. |
| Episodes and drift | Define the time axis and gap rule. Select an episode, inspect its contribution map, then review EWMA, CUSUM, distributions and lagged relationships. | Validate the sampling interval and the order of the signals before interpreting persistent changes. |
| Investigation report | Attach the relevant charts and tables, add observations and a conclusion, and export the investigation ZIP. Open the HTML and verify the periods, limits and contributing variables against the CSVs. | Retain the JSON, source identity, reference, calibration and validation files for replay. |

Detailed methods cover [projections](docs/METHODES_PROJECTION_ACP.md), [thresholds](docs/METHODES_SEUILS_ACP.md), [reconstruction](docs/ACP_CONTRIBUTIONS_RECONSTRUCTION.md), [regimes](docs/METHODES_GROUPES_REGIMES.md), [episodes](docs/EPISODES_ET_DERIVES_ACP.md) and the [investigation archive](docs/DIAGNOSTICS_ACP.md).

## Predictive modelling

Open **Modélisation prédictive**. Select the goal before the inputs. A soft sensor estimates a contemporaneous value. A forecast estimates a later value using information available at its origin.

![Four prediction and performance objectives](docs/images/guide/12-prediction.png)

### Fit, compare and reuse a soft sensor

1. Choose **Estimer une mesure actuelle · Capteur logiciel → Ajuster un capteur logiciel**. Use the full example, select `kwh_t` as Y, `period_start_utc` as the clock and only `charge` and `vibration` as X. Do not include `panne`, the campaign ID or future values.
2. Choose **Régression linéaire (OLS)** and reserve the last 20% for validation. Click **Ajuster le modèle**. Compare errors, measured versus predicted points, time traces and residuals on validation. In the example, these inputs miss the grade and configuration changes. The time trace exposes the systematic errors.
3. Under **Comparer les modèles**, use the same rows and cutoff. Compare OLS, Ridge and PLS (labelled **PSL** in this selector). Ridge shrinks coefficients and PLS uses components. Retain only models that improve later error and have plausible inputs. If enabled, compare the neural network and XGBoost on the same population. Record any cross-validation or tuning choices.
4. Use **Réduire le modèle et comparer** to review redundant variables. Give the retained sensor a name and select **Enregistrer le modèle dans le projet**. Download it for reuse. Save the target definition, units, order of predictors and preparation steps.
5. Return to **Ajuster un capteur logiciel**, open **Utiliser un capteur logiciel enregistré** and select or import the sensor. Predictor column names must match exactly. For OLS, Ridge or PLS choose **Navigateur** for local batch inference. Check the results against the Python model before using WebGPU or WebNN. Availability depends on browser, OS and drivers.
6. To test a missing probe, select **Simuler une panne de capteur**, choose a measured variable, define the outage windows and compare estimates to readings hidden for the exercise. Check errors by outage duration. Preserve the original readings.
7. For **Évaluer Kumo Tabular**, install the optional runtime, start with Small, review the weight download and choose the available execution backend. Compare with the example mean on later observations. Keep a record of any fallback to CPU.

![Soft sensor input and method selection](docs/images/guide/25-capteur.png)

![A simple model misses systematic changes in the measured signal](docs/images/guide/26-residus.png)

### Forecast one or several signals

1. Select **Prévoir une valeur future · Prévision chronologique**. Choose `kwh_t`, the UTC clock and **Persistance**. Check that consecutive observations are 15 minutes apart. An origin with no valid history cannot be evaluated.
2. Choose context length and horizons in steps. In the example, 1, 4 and 16 correspond to 15 minutes, one hour and four hours. Reserve the final period as test. Press **Évaluer les prévisions**.
3. Select each horizon. Compare the number of common origins, MAE, RMSE, 95th percentile absolute error, bias and scaled error. Download the metrics and the per-origin forecasts. Look for error concentrations at operating transitions.
4. Open **Saisonnalité et régressions sur retards**. Set a cycle justified by the clock and the process. For a 24-hour cycle, select seasonal persistence under **Méthodes de prévision**, increase **Longueur du contexte (pas)** to at least 96 and set the seasonal period to 96 steps. Compare seasonal persistence and lagged regression at the same forecast origins.
5. For a process or multichannel forecast, choose the target and available histories, then specify the actual publication delay for each input. A future laboratory result must never enter an earlier origin.
6. If available, compare GRU, Chronos, Chronos-Bolt and Granite TTM with the same baseline. Fetch weights explicitly when requested. For Chronos fine-tuning, fit on the earlier segment. Use **Modèles Chronos ajustés enregistrés** to restore a compatible saved fit.
7. Use **Prévoir après la dernière observation** only after settling on the model. This run can use all available history. Its future values have no measured test result yet.

![Forecast context, horizons and test period](docs/images/guide/23-prevision.png)

![Forecast and observations on the held-out period](docs/images/guide/24-evaluation.png)

### Track a healthy reference

1. Choose **Suivre l’efficacité ou un écart de fonctionnement**. Set the timestamp, equipment signal, operating state and explanatory conditions. Verify the timezone.
2. Select known healthy operation and an untouched later period. Match comparable regimes. Enter window and threshold settings under **Paramètres de référence et de surveillance**.
3. Examine errors at common timestamps and persistent deviations. Inspect changes in throughput, product and operating state before attributing drift to degradation.
4. For daily energy accounting, choose **Créer un modèle énergétique → Ouvrir l’analyse énergétique** and follow the dedicated workflow below.

### Optional runtimes

Use only the extras required on the machine. Repeat the desired extras on each `uv sync`. Some methods need a separate model download. Running the standard examples does not require any model weights.

| Optional method | Add to the sync command | First check |
|---|---|---|
| Gradient boosting | `--extra xgboost` | Compare on the same chronological holdout as OLS |
| GRU | `--extra torch` | Context, training history and execution device |
| Chronos and Chronos-Bolt | `--extra huggingface` | Weight identity, cached files and horizon |
| Granite TTM R2 | `--extra ttm` | Supported context and horizon |
| Kumo Tabular | `--extra kumo` | [Model terms](https://huggingface.co/nvidia/Kumo-Tabular), runtime and memory |
| Windows DirectML experiment | `--extra kumo-directml` | Windows x64, compatible ONNX runtime and actual device assignment |

```sh
uv sync --locked --python 3.12 --extra ui --extra xgboost --extra huggingface --extra ttm
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

For detailed configuration, see [the prediction tutorial](docs/PROTOTYPE_WALKTHROUGH.md#régression-tabulaire-et-prévision-de-séries-temporelles).

## Monitoring

1. Open **Surveillance** and select **Mesure individuelle** to inspect a single tag. Set only the applicable limits in that tag’s units. Check a normal value, an exceedance and a missing value. A missing reading should remain indeterminate.
2. For **Résidu de prédiction**, transfer a fitted model with **Utiliser pour la surveillance**, choose the target and check the required inputs. Compare measured minus predicted values using the same preprocessing as the fit.
3. For **SPE** or **T²**, choose a transferred or saved PCA. Use **Ouvrir les réglages ACP** if no compatible basis exists. Verify the calibration sample and limit. A model without a limit can calculate the index but cannot classify an exceedance.
4. Download the Python formula where available. Check its outputs against a known historical observation before evaluating new data. The formulas do not write to a control system.

![Monitoring indicator and PCA formula selection](docs/images/guide/13-surveillance.png)

## Energy analysis

### Prepare interval data

1. Open **Analyse énergétique → Données et préparation**. Select the source or open **ExempleOLS**. For spreadsheets, confirm the worksheet. For CSV files verify delimiter, decimal mark, encoding and header row. Read the preview before mapping.
2. Set **Colonne temps**, **Colonne cible** and **Colonnes de procédé**. Distinguish average power over an interval, instantaneous power and energy already accumulated over an interval. Confirm the physical meter boundary and units from the source definition.
3. Set whether the timestamp is the interval start or end. For interval starts, select the explicit end column if available. Leave that column out of **Colonnes de procédé**. In **Temps, couverture et politiques avancées**, set the source and plant timezones, frequency, nominal duration, local day boundary and coverage rules. For Québec use `America/Toronto`. A constant 1 MW yields 23, 24 or 25 MWh depending on the local day.
4. For average power, energy is the sum of power in MW multiplied by elapsed hours. Choose the original **Unité source**. PlantMV converts kW to MW and kWh to MWh automatically. Summing already integrated energy twice produces the wrong result. Do not treat a cumulative register as interval energy.
5. Set each predictor’s aggregation and unit. Review duplicate timestamps, gaps, invalid readings and incomplete periods. Click **Préparer et enregistrer le projet**. Reconcile a normal day and a clock-change day to the original source.

![Mapping an hourly source for a daily energy model](docs/images/guide/14-source.png)

### Build variables and protect exclusion rules

1. Open **Variables, anomalies et filtres**. Add a sum, difference, interaction, ratio, positive lag or backward rolling mean. Choose operands, units, window and a process rationale. Check denominator zeros and unavailable initial rows.
2. Under **Drapeaux**, choose a measurement, **IQR** or the sample standard deviation, a multiplier and the side. The IQR method uses the distance between the 25th and 75th percentiles. A value exactly on the boundary stays inside.
3. Under **Référence des seuils**, choose **Plage d’entraînement**. Enter an inclusive start and exclusive end in UTC. The reference uses available measurements before filtering. To exclude flagged rows, the reference must fit within training. The all-values option is for descriptive inspection.
4. Enter **Raison du repérage**, click **Ajouter le drapeau** and **Appliquer et enregistrer les variables/filtres**. Review the saved thresholds and rows. Creating a flag alone does not remove any observations.
5. For a documented exclusion, use **Filtres → Exclure un drapeau revu**, identify the reviewed flag, supply the reason and click **Ajouter le filtre**. Reapply and inspect **Audit avant/après par filtre**. For fixed engineering limits, use the corresponding minimum or maximum filter. Review the final sample on the time axis.
6. To repair an older reference, set the two dates and choose **Réviser la référence d’un drapeau existant → Affecter cette plage au drapeau**. Reapply the recipe. Existing archived candidates remain readable. A new fit blocks an exclusion that learned from later data.

![The start is included and the end is excluded from the reference](docs/images/guide/21-drapeaux.png)

### Fit and compare OLS and PLS

1. Open **Modèles OLS et PLS**. Choose the target and predictors. Start with throughput, then include justified material or production terms. Exclude signals that directly contain the target or could absorb the saving being evaluated.
2. Select **Une coupure** or **Plages explicites**. Choose a chronological training period followed by validation. Check shared complete rows, the effect of missing predictors and the number of components.
3. If the later period influenced model, variable or filter selection, mark **Validation réutilisée pour choisir le modèle** and retain a fresh period for final testing. Give the candidate a unique name. Click **Ajuster OLS + PLS et sauvegarder**.
4. Open **Résultats et export** and select candidates to compare. Verify the target, date range, units and exclusions first. Read the OLS screening status, including failures, unevaluated items and manual checks. PLS is reviewed separately. An application status alone does not establish programme approval.
5. Inspect predictions, residuals and bias over time. Under **Population de la matrice de Pearson**, switch between **Entraînement**, **Validation** and **Ensemble descriptif**. Open **Valeurs de la matrice affichée** for numbers. A pooled result can obscure a regime change.
6. Inspect the OLS coefficients, intervals, variance inflation and residual dependence. For PLS review components, variable importance (VIP), loadings and scores. OLS coefficient tests cannot be applied to PLS by copying the OLS calculations.
7. Under **Exclusions et lignes** and **Configuration**, reconcile the saved mask and recipe. Review **Références des drapeaux avant filtrage**. Download the standalone HTML and XLSX. The workbook separates `Correlation`, `Correlation_Validation` and `Correlation_Ensemble`. `Flag_References` and `Flag_Reference_Rows` document threshold inputs.

![Common training and validation settings](docs/images/guide/15-modeles.png)

![Saved candidate, status and outstanding checks](docs/images/guide/16-resultats.png)

![Selecting the correlation population and reading PLS importance](docs/images/guide/17-populations.png)

**Reproduction check.** In the generated energy example, the IQR rule uses 79 reference measurements before filtering. Its limits are 643.75 and 975.59 MWh. The model uses 74 training days and 28 validation days. These numbers refer to the training project only.

## Regression diagnostics

### Check an influential date

1. Open **ExempleOLS**. Go to **Analyse énergétique → Résultats et export**, choose **Candidat détaillé** and enable **Examiner la régression OLS**. PlantMV checks observations and archived predictions before rebuilding the training design.
2. Under **Influence des observations**, choose the first training date sorted by Cook’s distance. Leverage indicates an unusual combination of predictors. The internally studentised residual measures how unusual the prediction error is, allowing for leverage. Cook’s distance measures how much one observation affects the fit.
3. Locate the orange point in the time trace, residual-versus-fit plot and normal quantile plot. Open **Mesures de la période et classement complet** and verify duration, load, maintenance and meter quality. Influence can be undefined at unit leverage or near-zero residual variance.
4. Enable **Simuler le retrait de la période choisie** and record why the date needs investigation. Compare RMSE and bias over the same later dates. Check **Prévisions de validation avec et sans retrait**. This simulation leaves the stored candidate unchanged.

The generated 8 March 2026 observation spans 23 hours in Toronto. Its residual is approximately −32.12 MWh and Cook’s distance is 0.601. Simulating removal lowers validation RMSE from 2.020 to 0.296 MWh/day. The local calendar day is valid. Check how the model handles operating hours before considering an exclusion.

![Selecting a training date and reviewing influence](docs/images/guide/18-influence.png)

### Compare predictor blocks

1. Under **Ordre des blocs et retard maximal**, assign production to block 1, temperature to block 2 and their interaction to block 3. Variables with the same number enter together.
2. Read **Blocs de prédicteurs**. Each step uses the complete rows for all terms. Verify counts, coefficient signs, change in training R², validation RMSE and measured-minus-predicted bias. The last step should reproduce the full model.
3. For **ExempleOLS**, the validation RMSE falls from 9.512 through 6.108 to 2.020 MWh/day. If these results guide a model choice, record reuse of the validation period. Reserve fresh observations for the final assessment.

![Cumulative terms on a common population](docs/images/guide/19-blocs.png)

### Check serial dependence and save the review

1. Set **Retard maximal en périodes** to 7 for a week of daily observations. Under **Dépendance des résidus**, read elapsed hours and pair counts for each lag. Open **Séquences d’entraînement continues**. A gap breaks a sequence, and clock changes can give different durations at the same calendar lag.
2. Compare classical standard errors with HC3, which allows unequal residual variance. HAC can also account for serial dependence. This implementation requires an uninterrupted regular sequence and a lag smaller than the sample. These diagnostics leave the saved OLS tests and PLS results unchanged.
3. Choose **Télécharger le diagnostic OLS en JSON**. Keep settings, tables, dates, validation predictions and the sensitivity reason with the private project.

![Residual dependence by actual elapsed time](docs/images/guide/20-residus.png)

## Frozen energy model

1. Create a separate project for each package version. In **Analyse énergétique → Modèle énergétique figé → Importer un paquet de modèle**, choose the intact R4 ZIP in **Paquet du modèle (.zip)** and click **Importer le paquet**. A successful import replaces the package in that project.
2. In **Modèle à appliquer**, keep the primary equation. Set **Données à évaluer** to **Référence fournie dans le paquet**. Open **Coefficients figés et qualité de référence**. Compare one included and one excluded day under **Résultats quotidiens**.
3. Switch to **Suivi fourni dans le paquet**. Check **Jours retenus**, **Qualité des journées** and energy coverage. Use the inclusive follow-up dates to isolate an incident, then click **Toute la période** to reconcile the archive.
4. Check expected mean MW multiplied by actual local hours for each day. The regression residual is measured minus predicted. Follow-up savings use adjusted reference minus measured energy. Negative days reduce the total. Nominal fractional savings uncertainty is undefined if total savings are zero or negative.
5. Open **Contrôle avec les résultats archivés**. Reconcile included dates, observed MWh, adjusted MWh and savings, in that order. Compare the difference with the displayed tolerance. Review **Résultats mensuels** and set **Journées du tableau → Toutes les journées** before **Exporter les résultats quotidiens (CSV)** to include exclusions.

![Frozen package, equation and evaluation period](docs/images/guide/22-archive.png)

The [French package walkthrough](docs/TUTORIEL_MODELE_ENERGETIQUE.md) describes the file layout, signs and tariff calculation. An exact replay establishes agreement with the package over the selected dates. Attribution of a change to an intervention requires additional evidence.

## Worked mill studies

These exercises use the columns and processing order from the 2025 Dolbeau S400 R4 archive. The data owner can reproduce the results locally. Keep the archive, generated files and measured results in private storage. The [local study script](examples/reference_locale.py) reads two reference CSVs directly from the ZIP. Give it an existing archive and a new output directory outside the checkout. Replace the example paths below.

```sh
uv run --no-sync python examples/reference_locale.py "/private/path/PlantMV_Dolbeau_S400_R4.zip" "/private/path/r4-review"
```

| Private output | Use |
|---|---|
| `horaire.csv` | Energy preparation, hourly predictors and eligibility |
| `jours.csv` | Accepted daily observations for correlation and PCA |
| `phases_grade.csv` | Four hourly readings per eligible grade sequence |
| `correlations.csv` | Raw, rank and partial results for three populations |
| `couverture.csv` | Representation and later masked errors for each measurement |
| `contrastes.csv` | Paired mean difference, confidence limits and p-value |

### Does composition improve the energy baseline?

1. Load `horaire.csv` in **Analyse énergétique → Données et préparation**. Use `timestamp_utc` and `interval_end_utc` as explicit interval bounds, UTC as source time, `America/Toronto` as plant time, midnight for day start and full coverage (1.00). Set `site_mw` to mean interval power in MW and request daily MWh.
2. Aggregate `Q`, `QS`, `V`, `D` and `retenu_reference_2025` by mean. The archive contains one-hour intervals. `QS` is hourly load times the fir fraction. Multiplying the two daily means can produce a different result. Save the preparation.
3. Add a **Minimum** filter of 1 on `retenu_reference_2025`. Record reuse of the historical cohort and apply the filter. For an optional IQR review, use the half-open interval from 1 January 2025 05:00 UTC to 1 October 2025 04:00 UTC. Retain flagged days and compare the threshold reference count with the filtered training count.
4. Fit `target_energy_mwh` against `Q`, `QS`, `V` and `D` in this order with two PLS components. Start validation on 1 October 2025 at 04:00 UTC, local midnight. Mark validation as reused. The daily OLS fit has a free intercept. The frozen R4 equation scales predicted power by the actual duration of each day.
5. Assign one term per block. Compare the change in RMSE with the direction of bias. Review the most influential day and the 24-hour residual correlation. An improvement in predictive error does not measure energy savings.

### Does MP5 flow add information beyond load and speed?

1. Import `jours.csv` with `date_locale` as the local calendar date. Create disjoint groups before and from 1 October 2025. Under **Études statistiques → Corrélation**, select flow `D` and daily energy `Y`, controlling for load `Q` and speed `V`.
2. Run on each group and then on all dates. Compare counts and values with `correlations.csv`. Check the residual scatter for clusters by grade. A strong pooled correlation can be driven by operating conditions shared by both signals.
3. Fit a two-component PCA on `Q, QS, V, D, Y` using the earlier group. Hold back the later group for masked reconstruction. Compare the per-variable table with `couverture.csv`. Evaluate energy errors in MWh/day and speed errors in m/min. Rank comparisons based on raw errors across different units are misleading.

### Does site power change after a grade transition?

1. Import `phases_grade.csv` with `period_start_utc` as the clock. Each run begins at a documented change between consecutive hours. The first eight hours must have continuous, eligible readings of the same grade. Phase 0 covers hours 1–2 and phase 1 covers hours 7–8.
2. Choose **Études statistiques → Essais et événements → Comparer des campagnes**, **Apparié ou répété**, condition `phase`, pair ID `campagne`, order 0 then 1 and outcome `site_mw` in MW. Use **Moyenne** and leave **Tests de rangs** off.
3. Click **Afficher les résultats**. Compare phase 1 minus phase 0 with `contrastes.csv`. Check complete pairs and the interval around the difference. Investigate short runs omitted by design and changes of load within each pair before drawing a process conclusion.

### Are two historian power channels independent?

1. In the hourly PI workbook, inspect `Statut_points` and then `Moyennes_horaires`. Check each channel’s units, equation and measurement boundary. Use `Debut_UTC` and `Fin_UTC` to verify uniqueness, spacing and interval length.
2. In a worksheet, display the two site signals and cogeneration on the same time span. Inspect missing times before any replacement. Use the dictionary to document the three channel definitions.
3. Run raw and rank association on the two site signals with cogeneration as the control. Inspect common rows and residuals. A near-duplicate signal may incorporate the outcome itself. Verify its source before using it as a predictor or independent meter check.

The available energy records do not establish independent equipment failure onsets. Use the generated event exercise until a validated incident log can supply those labels.

## Operations and troubleshooting

| Symptom | Steps |
|---|---|
| A project cannot find its source | Check the data directory and original file identity. Restore the corresponding backup before rerunning a recipe. |
| The model refuses an exclusion | Review the active flag’s reference dates, reapply the recipe and check the split. Keep the original project for comparison. |
| Daily counts differ | Check source time zone, interval end convention, coverage and the 23- or 25-hour local day. Review excluded dates before adjusting thresholds. |
| An estimate or test is blank | Check common rows, constant inputs, duplicate controls, missing temporal pairs and available degrees of freedom. An undefined result is different from zero. |
| A prediction backend is unavailable | Stop the server. Sync the intended extras together and restart in the same environment. Check local weights and hardware support before a long run. |
| A saved diagnostic cannot be reconstructed | Restore the matching source, filters and candidate. Avoid editing the project JSON or prediction files by hand. |

**Batch preparation.** Use a saved preparation recipe or compatible manifest. Verify the period count, incomplete periods, reported warnings and total energy before using the new output.

```sh
uv run --no-sync plant-energy-modeler prepare --config "/private/path/recipe.json" --output "/private/path/prepared"
```

**Local development.** Stop the server, back up the projects, update your checkout and synchronise the locked environment. Run the checks from the repository root.

```sh
git pull --ff-only
uv sync --locked --python 3.12 --extra ui --extra dev --extra xgboost
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

For additional exercises, see the [French walkthrough](docs/PROTOTYPE_WALKTHROUGH.md), [training catalogue](docs/EXERCICES_FORMATION.md), [PCA methods](docs/DIAGNOSTICS_ACP.md) and [site-wide study notes](research/site_entier_2026-10-05/README.md). Contributors should review the [statistical contract](docs/statistical-contract.md), [architecture](docs/ARCHITECTURE_GUARDRAILS.md), [roadmap](docs/ROADMAP.md) and [repository instructions](AGENTS.md).
