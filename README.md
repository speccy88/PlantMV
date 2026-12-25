# PlantMV user guide

## Browser application

[Open PlantMV in your browser](https://speccy88.github.io/PlantMV/) · [Illustrated browser guide](WEB.md) · [Compare two grades](https://speccy88.github.io/PlantMV/?groups=grade#compare) · [PCA biplot](https://speccy88.github.io/PlantMV/?groups=grade#pca)

PlantMV Web runs in English and French. Import CSV, Excel, Parquet or SQLite data, compare process trials, fit predictive models, monitor measurements and calculate energy baselines. Imported observations are processed locally. The public example contains simulated data.

To investigate an operating period, open **Trends & statistics**, select a highlight colour and drag over a time range. Choose **Open PCA scores** to find the same observations. Drag a rectangle or use **Lasso** to mark a cluster. Choose **Biplot** to overlay variable directions on the scores and inspect the same rows on the signal trends.

Choose **By category** to colour observations by grade or operating configuration. **Groups** lets you name or isolate a selection. In **Compare groups**, select a reference and comparison, then click a ranked difference to inspect the two distributions. The [browser guide](WEB.md#compare-two-groups-of-observations) explains how to interpret the results.

![Linked PCA scores and process trends in PlantMV Web](docs/web/selection.png)

The browser application lives in [web](web/). Its [tests](web-tests/) and documentation stay in the source branch. GitHub Pages serves only the browser files from `gh-pages`.

## Desktop application

PlantMV is a local application for analysing industrial process data, estimating energy baselines, comparing operating trials and investigating sensor behaviour. This guide uses the English interface. All screenshots and the two training projects use generated observations. The [worked plant studies](#worked-plant-studies) run on local files held by the data owner.

| I want to… | Start here | Result |
|---|---|---|
| Install PlantMV or practise offline | [Installation and examples](#installation-and-examples) | A project you can reopen |
| Load, organise and check a dataset | [Projects and data](#projects-and-data) | A documented analysis with stable observation IDs |
| Compare time series, distributions and groups | [Worksheets](#worksheets) | Linked charts and group summaries |
| Align signals and investigate data quality | [Preprocessing](#preprocessing) | A sequence of reviewable transformations |
| Compare raw, rank and partial correlations | [Statistical studies](#statistical-studies) | Common observations, coefficients and residuals |
| Evaluate an operating trial or grade change | [Operating trials](#operating-trials) | Effects and uncertainty in physical units |
| Count false alarms or predict a confirmed fault | [Events and alarms](#events-and-alarms) | Episodes, lead times and later performance |
| Diagnose a process excursion | [Principal component analysis](#principal-component-analysis) | Sensor coverage, contributions and an investigation report |
| Estimate a measurement or forecast a signal | [Predictive modelling](#predictive-modelling) | A model or predictions on later data |
| Reproduce indicator calculations | [Monitoring](#monitoring) | A formula and its input requirements |
| Build and audit an energy baseline | [Energy analysis](#energy-analysis) | Comparable OLS and PLS candidates, HTML and Excel |
| Diagnose unstable coefficients or unusual days | [Regression diagnostics](#regression-diagnostics) | Influence, sensitivity, predictor blocks and residual diagnostics |
| Apply an existing equation | [Frozen energy model](#frozen-energy-model) | Reference and follow-up reconciliation |
| Reproduce the 2025 cases | [Worked plant studies](#worked-plant-studies) | Private, locally calculated results |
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

### Choose the interface language

1. In the sidebar, open **Language** and choose **English**. French is the default for existing installations.
2. To start directly in either language, open [PlantMV in English](http://127.0.0.1:8501/?lang=en) or [PlantMV in French](http://127.0.0.1:8501/?lang=fr). The language setting controls the interface. Your original data and numerical results stay unchanged.
3. To reproduce the English column names shown in this guide, generate the example below. Existing datasets keep their own headers.

### Generate two training examples

Run these commands in a second terminal in the PlantMV directory. Use a fresh project name if the energy example already exists.

```sh
uv run --no-sync python examples/process_trials.py
uv run --no-sync python -c "from pathlib import Path; from plant_energy_modeler.workbench import run_sanitized_walkthrough; run_sanitized_walkthrough(Path('projects/EnergyReview').resolve(), english=True)"
```

- **Trials** uses `process_trials.csv`. Create this project and import the file as described below. It contains 64 campaigns, each with 24 readings spaced 15 minutes apart. The examples use all 1,536 rows unless stated otherwise.
- **EnergyReview** opens directly through **Open**. It includes the source, preparation, flags, filters and a saved OLS/PLS comparison.
- **Training exercises** opens a separate tutorial window. Choose **PlantMV features** for individual procedures or **EXPLORE training in PlantMV** for the course exercises. These cover the boiler, turbine, SO₂, flotation, digester, silicon and polymer examples. Supply your own course files when requested. Move any work you intend to keep into a normal project before closing a temporary workshop.

## Projects and data

1. Click **New**, enter a unique **Project name** such as `Trials`, and click **Create**. To resume, choose **Open → Project to open → Open project**.
2. Expand **Data library**, select the CSV, XLSX, Parquet or SQLite source and click **Validate and import into data**. For rejected files, open **Files to correct in data**. Check that an apparent timestamp or meter reading has the correct storage type.
3. Select **Multivariate analysis** in the sidebar. Choose **Project source**. If a source is already active, open **Change project source**. For Excel, choose the worksheet containing the observations. For SQLite, select a table and **Use this table**, or select an extraction, the signals, time range, reading method and timestamp position. Check the resulting time grid.
4. Confirm the filename and analysis name above the worksheet. New sheets may start empty. Open **Configure worksheet** and choose at least one display.
5. To compare different questions on the same source, expand **Project analyses → New analysis**. Choose all variables or **Select variables**, select the required columns, name the analysis and click **Create analysis**. Use **Save variables** to update the selection. Switch analyses and check that the expected groups and preparation steps return.

![Project navigation and worksheet composer](docs/images/guide/01.png)

![Analysis selector for a shared source](docs/images/guide/27.png)

A project references its data source in the library. Back up the source and project together. By default, datasets are under `data/` and projects under `projects/`. Set `PLANTMV_DATA_DIR` and `PLANTMV_PROJECTS_DIR` before launch to use other private directories. Set `PLANTMV_PROJECT_PATH` to the project to open on startup. Keep plant files, project folders, exports and credentials outside version control.

## Worksheets

1. Under **Worksheets**, click **New worksheet**, choose the type, edit the proposed name and press **Create worksheet**. Use **Active worksheet** to switch.
2. In **Configure worksheet**, select panels and click **Apply to worksheet**. Hover over a question mark to see what a panel calculates.
3. Under **Order and layout**, select an element. Use **Duplicate** to compare settings, **Move up** or **Move down** to reorder and **Place next to previous item** for a side-by-side comparison. Save the settings.
4. Set **Data to display** to **Raw**, an intermediate step or **Prepared**. Check the source, preparation and display counts before reading any chart.

### Inspect values and distributions

| Panel | Procedure | What to check |
|---|---|---|
| Variable catalogue | Open the catalogue, find the signal and inspect its type and metadata. | Numeric measurements, codes, units and missing values |
| Data table | Locate an observation, inspect its neighbours and compare with the source. | Quality messages, timestamps and unexpected zeros |
| Analysis summary | Review source and prepared counts, then expand the measurement chart. | The effect of masking cells versus deleting rows |
| Statistics for all variables | Choose the measures, scope and date range. Compare the counts before the means or quantiles. | Variables can have different denominators |
| Statistics by group | Create groups, select the measures and compare the same units over comparable operating windows. | Unequal size and overlap |
| Distribution | Choose one measure and inspect its histogram. Change the grouping or interval and check whether the shape persists. | Skew, multiple operating regimes and rounding |
| Box plots | Select measures, display individual points and compare categories or groups. | An isolated point deserves a source check |
| X/Y scatter plot | Set X and Y, enable **Show regression line**, select a cluster and inspect its dates. | Curvature, slope units, residual spread and restricted ranges |

### Time series and linked selections

1. Add **Variable grid**. In **Variables and timestamps**, use `period_start_utc` for time and choose `load`, `kwh_t` and `vibration`. Use **Points** for individual observations or **Lines** for trends.
2. Select automatic or custom organisation. Change grid sorting or page. Drag over the time preview or open **Enter dates and times**. Adjust **Y-axis limits** only if the displayed range remains meaningful.
3. Click **Open details** on a signal for a single time trace. Use **Overlay variables** for signals with compatible units. Keep separate axes or panels when units differ.
4. Select a time interval or a set of points. In **Selection and groups**, name the group, choose its marker and save it. Open a scatter plot or score plot and check the same observations. To edit a group, select it and update membership or appearance. Check downstream comparisons before deleting it.
5. Under **Analysis display filters**, restrict visible groups or values. Clear the selection and filters to restore the full view. A display filter affects the statistical studies. Energy candidates use their own saved exclusion recipe.

![Time grid with linked observations](docs/images/guide/10.png)

![Group membership and marker controls](docs/images/guide/28.png)

## Preprocessing

Open **Preprocessing**. Each saved step operates on the output of the previous step. Use **Step history** to verify the order and **Remove last step** to undo the latest change.

![Preprocessing controls](docs/images/guide/09.png)

1. **Trimming**. Choose selection, group or **Fixed limits**. Select the variable and limits, review **Affected data** and record the reason. Remove a row when the entire observation is invalid. Mask an individual cell when only one measurement is affected. Verify which analyses lose the row when they require complete inputs.
2. **Smoothing**. Choose the signal and window, compare the preview with the raw trace and save the step. Check peak attenuation and timing. For forward prediction, use only readings available at the prediction time.
3. **Other transformations → Calculated variable**. Name the derived quantity, choose the operation and inputs, then inspect units and missing results. Compute a weighted fraction at the sampling interval before averaging it over a day.
4. **Replace missing values**. Inspect the gaps first, select the intended method and compare the recovered values to the original series. An interpolated value can depend on the future. Never interpret it as a measured reading.
5. **Time shift**. Choose the variable, clock and minutes. A positive 60 places the 09:00 measurement at 10:00 if the matching timestamp exists. Inspect the lag diagnostic before interpreting a peak. Clock alignment alone cannot establish a process delay.
6. Return to **Worksheets**. Compare the same time span at the raw and prepared stages. Keep a holdout period out of any tuning decision. The energy outlier guard covers exclusion flags, not arbitrary upstream transformations.

## Statistical studies

### Choose the unit and document tags

1. Open **Multivariate analysis → Statistical studies → Guide**. Select the decision and the observation unit. The guide distinguishes successive measurements, independent campaigns and repeated observations. Use the suggested shortcut or select a tool directly.
2. Choose **Dictionary**, select a variable and enter its role, unit, source or formula, time basis, aggregation, availability and plausible bounds. Save each definition.
3. In the synthetic example, define `campaign` as **Identifier**, `grade` as **Code**, `configuration` as **Intervention**, `load` and `vibration` as **Measurement**, `kwh_t` as **Outcome** in kWh/t and `event_onset` as **Event**. These roles keep declared codes out of quantitative study selectors. Review any historical settings separately.
4. Examine missing, invalid and out-of-bounds counts. The dictionary flags suspicious measurements without changing the source. A measured zero is distinct from a missing reading. Download the JSON dictionary. To reuse it, import it in the destination analysis, check the matching names and confirm the merge.

![Decision and observation unit](docs/images/guide/02.png)

![Documenting specific energy and the time basis](docs/images/guide/03.png)

### Compare raw, rank and adjusted associations

1. Use **Correlation matrix** for all numeric variables or a subset. Select a cell. The matrix uses finite observations for each pair. Grey cells have no defined coefficient. Expand the coefficient and count tables.
2. For many variables, add **Correlations by reference variable**, choose one reference and sort by signed or absolute association. Check the counts and the scatter plot before shortlisting an input.
3. Open **Spearman and partial correlation** on the selected pair, or use **Statistical studies → Correlation**. For the generated CSV, set X to `load`, Y to `kwh_t` and **Control variables** to `vibration`. Clear the group and date filters.
4. The 1,536 common rows give Pearson −0.2749, Spearman −0.3188 and adjusted Pearson −0.2757. This generated control changes the result very little. For an actual process, justify why a control could affect both signals and precedes the effect being studied.
5. Compare the left plot with the right plot. The latter correlates residuals from two linear fits using the same controls and intercept. Tied values receive average ranks. If controls remove all variation or are redundant, review their definitions. Do not read serially related samples as independent trials.
6. Click **Archive result**. Open **Archives**, select the saved result and inspect its settings and population. This is a snapshot, independent of later changes. The JSON includes source IDs and the CSV contains point values and residuals. CSV IDs start at zero, while displayed row numbers start at one.

![Raw and residual scatter plots on the same rows](docs/images/guide/04.png)

## Operating trials

Use **Statistical studies → Trials and events**. The unit of analysis is usually a run, campaign or matched pair. Duplicating historian readings must not increase the number of independent campaigns.

### Compare conditions

1. Select **Compare campaigns**. In the generated CSV, choose `configuration` as **Condition or phase**, **Independent** as **Design** and `campaign` as the identifier.
2. Put condition 0 first and 1 second. The primary contrast is the second condition minus the first. Choose the minimum worthwhile change before viewing the results.
3. Set the outcome to `kwh_t`, choose **Mean** and enter kWh/t. For a single measurement use **Single row**. For differing production totals use **Ratio of sums** with interval kWh as the numerator and positive tonnes as the denominator. A simple mean of interval ratios gives each interval the same weight regardless of production volume.
4. Toggle **Show results**. The example has 32 campaigns per condition. The mean difference is about −8.29 kWh/t. Inspect **Conditions**, **Contrasts** and **Units analysed**. Check the interval, missing cells and number of units before interpreting the change.
5. For repeated phases, choose **Paired or repeated** and a stable ID linking the conditions. Check **Incomplete blocks**. A missing required reading removes its campaign-condition cell. A paired comparison requires a complete block.
6. For more than two conditions, append the other conditions after the primary contrast. Inspect the overall test before individual comparisons. **Rank tests** switches to rank tests. Pairwise p-values use the Holm correction. The reported 95% intervals describe individual mean differences.

![Campaign design and unit selection](docs/images/guide/05.png)

| Design | Two conditions | Three or more | Rank alternative |
|---|---|---|---|
| Independent runs | Welch t test | Welch ANOVA | Mann–Whitney or Kruskal–Wallis |
| Same units in each condition | Paired t test | Repeated measures ANOVA with Greenhouse–Geisser correction | Signed-rank or Friedman |

Inspect the independence of the units, outliers, spread and the distribution of paired differences. A rank test can reflect differences in distribution shape. It does not always test a difference in medians.

### Compare configurations by grade and load

1. Select **Adjust by grade and load**. Keep the same outcome, units and two configurations. Select `grade`. Run once without a load adjustment to inspect the grade-specific differences.
2. Enable **Adjust for initial load** with `load`. The covariate must be known before the intervention and constant within each campaign. Check **Coverage by grade**. PlantMV restricts the comparison to the shared range and estimates the contrast at its midpoint.
3. At the synthetic load of 53.5, the estimated differences are −22.00 kWh/t for grade 0 and +5.42 kWh/t for grade 1. The pooled change would hide the increase for grade 1. Inspect the individual intervals and **Configuration × grade interaction** before claiming that effects differ.
4. Test **Separate slopes by condition** when the relationship to load may differ. Check the observations near the target. Unsupported estimates are withheld. Review freeness, strength or reject rate as separate outcomes if the intervention can change them.
5. Archive the result or download the JSON. Keep the raw data and definitions private. A campaign comparison alone does not establish verified savings.

![Grade-specific effects, common support and intervals](docs/images/guide/06.png)

## Events and alarms

### Validate an existing alarm

1. In **Trials and events**, select **Validate alarms**. Choose `period_start_utc`, `campaign`, `event_onset` and `alarm`. Enter the source and definition of the confirmed event. For the training dataset, enter “Synthetic onsets from process_trials.py”.
2. Use one row per timestamp, with 1 for a verified onset, 0 for confirmed absence and blank for an unknown state. A sustained alarm is a single episode. Do not use the alarm itself as the confirmed event.
3. Set **Sampling interval (min)** to 15 and **Horizon (steps)** to 2. An onset in the next 30 minutes is eligible. Gaps and campaign boundaries interrupt the history. Toggle **Show results**.
4. Read **Episodes**, **Events** and **Coverage**. The first warning receives detection credit. Check repetitions, missed onsets and censored windows. The example has 39 detections, 29 misses and 121 false alarms over 352 covered hours, or about 0.344 false alarms per hour.
5. Compare lead time to the delay needed to intervene. Record the range of equipment states represented in the validation.

![Event counts and eligible observation time](docs/images/guide/07.png)

### Predict a future event

1. Select **Predict an event**. Use the same verified onsets, clock, campaign and horizon. Select only `vibration` in the training example. Exclude inspection findings, future observations and predictors computed after the forecast time.
2. Set **First validation campaign** to 49. Preselect 0.15 as the illustrative threshold. Confirm the event source and enable results. A campaign must stay entirely on one side of the cutoff.
3. Check **Windows by period**. In this example 1,056 training and 352 validation windows have known outcomes. Scaling and the regularised logistic model are fitted on the training period.
4. In **Validation predictions**, compare the Brier score against the constant training event rate. In the example, the score falls from about 0.0873 to 0.0833. Lower is better. Also check precision, recall, event prevalence, false alarms per covered hour and lead time. Overlapping windows can refer to one event.
5. Inspect **Calibration**, **Coefficients** and **Detailed predictions**. Compare average probabilities with observed frequencies. Check the direction and units of each odds ratio. If you tune the threshold after seeing validation, reserve new campaigns for final evaluation.

![Logistic validation and probability calibration](docs/images/guide/08.png)

## Principal component analysis

### Fit and interpret a reference

1. Create a **PCA** sheet for a quick projection or a **PCA diagnostics** sheet for investigation. In a composed sheet add **Observation projection (scores)**, **Variable projection (loadings)** and **PCA model summary (R² and Q²)**.
2. Open **Worksheet PCA model**. Select continuous measurements at a consistent time basis. For the example keep only `load`, `kwh_t` and `vibration`. Remove identifiers, grade numbers, flags and the fault label.
3. Start with two components. Use the included observations for the training illustration. For an operational study, use **Define a set by period or category** or groups to identify a healthy reference. Open **Calibration, validation and analysis sets**. Keep validation separate from fitting and threshold selection.
4. Click **Fit PCA model**. Check complete rows and excluded measurements. Compare cumulative R² with masked cross-validation Q² across ranks. Raising R² alone does not establish that another component improves reconstruction.
5. Choose the score axes, colour by group or variable and select an unusual point. Follow the same row in its time series. Inspect the loading plot, correlation circle and squared representation quality before interpreting a short vector. Use the biplot to inspect directions. Axis sign changes do not change the fitted subspace.
6. Examine **PCA tables** for centred and scaled measurements, covariance, eigenvalues, eigenvectors and scores. Save a named analysis in the project. Reopen it through **PCA analysis library** to recover its reference and settings.

### Evaluate each sensor

1. Expand **Variance represented by sensor** below the R² and Q² summary. Change **Components included in diagnostics**. The table shows the sum of squared correlations between each standardised tag and the retained components.
2. On all 1,536 training rows with the three example measurements and two components, `kwh_t` is the least represented at about 64.47%. The screenshot is exploratory. It has no independent validation.
3. Supply a held-out group for masked RMSE, measured-minus-estimated bias, valid pairs and indeterminate counts. Each sensor is hidden before it is estimated. A high percentage on the training set can coexist with poor masked predictions.
4. Click **Export coverage CSV**. Changing the diagnostic rank leaves the fitted model and alarm limits intact. Recalibrate and validate before adopting a new operating rank.

![Per-sensor coverage and diagnostic rank](docs/images/guide/11.png)

### Investigate an excursion

| Tool | How to use it | Interpretation |
|---|---|---|
| T² and SPE | Set a calibration sample and percentile or justified manual limits. Compare validation rates with reference rates. Select an excursion. | T² measures distance within modelled directions. SPE measures unexplained variation. |
| Contributions and inspector | Open the selected observation, rank contributors, inspect the signed deviation and compare with a neighbouring normal observation. | A large contribution locates a statistical deviation. Check the historian or inspection record for a cause. |
| Reconstruction | Select one tag. Compare ordinary reconstruction and masked estimates against the held-out reading. Inspect error and coverage. | A full-rank projection can reconstruct an input exactly while leaving its masked estimate undefined. |
| Groups and regimes | Select non-overlapping conditions, compare profiles, inspect nearby historical points and evaluate the same measurements on validation. | Check operating support, sample size and whether the regimes share the same sensors. |
| Episodes and drift | Define the time axis and gap rule. Select an episode, inspect its contribution map, then review EWMA, CUSUM, distributions and lagged relationships. | Validate the sampling interval and the order of the signals before interpreting persistent changes. |
| Investigation report | Attach the relevant charts and tables, add observations and a conclusion, and export the investigation ZIP. Open the HTML and verify the periods, limits and contributing variables against the CSVs. | Retain the JSON, source identity, reference, calibration and validation files for replay. |

Before closing an investigation, reopen its HTML report and compare a selected observation, a threshold and the retained rank against the exported tables. Record which measurements were masked.

## Predictive modelling

Open **Predictive modelling**. Select the goal before the inputs. A soft sensor estimates a contemporaneous value. A forecast estimates a later value using information available at its origin.

![Four prediction and performance objectives](docs/images/guide/12.png)

### Fit, compare and reuse a soft sensor

1. Choose **Estimate a current measurement · Soft sensor → Fit a soft sensor**. Use the full example, select `kwh_t` as Y, `period_start_utc` as the clock and only `load` and `vibration` as X. Exclude `event_onset`, the campaign ID or future values.
2. Choose **Linear regression (OLS)** and reserve the last 20% for validation. Click **Fit the model**. Compare errors, measured versus predicted points, time traces and residuals on validation. In the example, these inputs miss the grade and configuration changes. The time trace exposes the systematic errors.
3. Under **Compare models**, use the same rows and cutoff. Compare OLS, Ridge and PLS. Ridge shrinks coefficients and PLS uses components. Retain only models that improve later error and have plausible inputs. If enabled, compare the neural network and XGBoost on the same population. Record any cross-validation or tuning choices.
4. Use **Reduce and compare models** to review redundant variables. Give the retained sensor a name and select **Save model to project**. Download it for reuse. Save the target definition, units, order of predictors and preparation steps.
5. Return to **Fit a soft sensor**, open **Use a saved soft sensor** and select or import the sensor. Predictor column names must match exactly. For OLS, Ridge or PLS choose **Browser** for local batch inference. Check the results against the Python model before using WebGPU or WebNN. Availability depends on browser, OS and drivers.
6. To test a missing probe, select **Simulate a sensor failure**, choose a measured variable, define the outage windows and compare estimates to readings hidden for the exercise. Check errors by outage duration. Preserve the original readings.
7. For **Evaluate Kumo Tabular**, install the optional runtime, start with Small, review the weight download and choose the available execution backend. Compare with the example mean on later observations. Keep a record of any fallback to CPU.

![Soft sensor input and method selection](docs/images/guide/25.png)

![A simple model misses systematic changes in the measured signal](docs/images/guide/26.png)

### Forecast one or several signals

1. Select **Predict a future value · Time series forecast**. Choose `kwh_t`, the UTC clock and **Persistence**. Check that consecutive observations are 15 minutes apart. An origin with no valid history cannot be evaluated.
2. Choose context length and horizons in steps. In the example, 1, 4 and 16 correspond to 15 minutes, one hour and four hours. Reserve the final period as test. Press **Evaluate forecasts**.
3. Select each horizon. Compare the number of common origins, MAE, RMSE, 95th percentile absolute error, bias and scaled error. Download the metrics and the per-origin forecasts. Look for error concentrations at operating transitions.
4. Open **Seasonality and lagged regression**. Set a cycle justified by the clock and the process. For a 24-hour cycle, select seasonal persistence under **Forecasting methods**, increase **Context length (steps)** to at least 96 and set the seasonal period to 96 steps. Compare seasonal persistence and lagged regression at the same forecast origins.
5. For a process or multichannel forecast, choose the target and available histories, then specify the actual publication delay for each input. A future laboratory result must never enter an earlier origin.
6. If available, compare GRU, Chronos, Chronos-Bolt and Granite TTM with the same baseline. Fetch weights explicitly when requested. For Chronos fine-tuning, fit on the earlier segment. Use **Saved fine-tuned Chronos models** to restore a compatible saved fit.
7. Use **Forecast beyond the last observation** only after settling on the model. This run can use all available history. Its future values have no measured test result yet.

![Forecast context, horizons and test period](docs/images/guide/23.png)

![Forecast and observations on the held-out period](docs/images/guide/24.png)

### Track a healthy reference

1. Choose **Track efficiency or changes in operating conditions**. Set the timestamp, equipment signal, operating state and explanatory conditions. Verify the timezone.
2. Select known healthy operation and an untouched later period. Match comparable regimes. Enter window and threshold settings under **Reference and monitoring settings**.
3. Examine errors at common timestamps and persistent deviations. Inspect changes in throughput, product and operating state before attributing drift to degradation.
4. For daily energy accounting, choose **Build an energy model → Open energy analysis** and follow the dedicated workflow below.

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

After adding a runtime, reopen the same project. Run a small prediction on a fixed validation period and compare it with the previous baseline before increasing the training history.

## Monitoring

1. Open **Monitoring** and select **Individual measurement** to inspect a single tag. Set only the applicable limits in that tag’s units. Check a normal value, an exceedance and a missing value. A missing reading should remain indeterminate.
2. For **Prediction residual**, transfer a fitted model with **Use for monitoring**, choose the target and check the required inputs. Compare measured minus predicted values using the same preprocessing as the fit.
3. For **SPE** or **T²**, choose a transferred or saved PCA. Use **Open PCA settings** if no compatible basis exists. Verify the calibration sample and limit. A model without a limit can calculate the index but cannot classify an exceedance.
4. Download the Python formula where available. Check its outputs against a known historical observation before evaluating new data. The formulas do not write to a control system.

![Monitoring indicator and PCA formula selection](docs/images/guide/13.png)

## Energy analysis

### Prepare interval data

1. Open **Energy analysis → Data and preparation**. Select the source or open **EnergyReview**. For spreadsheets, confirm the worksheet. For CSV files verify delimiter, decimal mark, encoding and header row. Read the preview before mapping.
2. Set **Time column**, **Target column** and **Process columns**. Distinguish average power over an interval, instantaneous power and energy already accumulated over an interval. Confirm the physical meter boundary and units from the source definition.
3. Set whether the timestamp is the interval start or end. For interval starts, select the explicit end column if available. Leave that column out of **Process columns**. In **Time, coverage and advanced policies**, set the source and plant timezones, frequency, nominal duration, local day boundary and coverage rules. For this example use `America/Toronto`. A constant 1 MW yields 23, 24 or 25 MWh depending on the local day.
4. For average power, energy is the sum of power in MW multiplied by elapsed hours. Choose the original **Source unit**. PlantMV converts kW to MW and kWh to MWh automatically. Summing already integrated energy twice produces the wrong result. Do not treat a cumulative register as interval energy.
5. Set each predictor’s aggregation and unit. Review duplicate timestamps, gaps, invalid readings and incomplete periods. Click **Prepare and save project**. Reconcile a normal day and a clock-change day to the original source.

![Mapping an hourly source for a daily energy model](docs/images/guide/14.png)

### Build variables and protect exclusion rules

1. Open **Variables, anomalies and filters**. Add a sum, difference, interaction, ratio, positive lag or backward rolling mean. Choose operands, units, window and a process rationale. Check denominator zeros and unavailable initial rows.
2. Under **Flags**, choose a measurement, **IQR** or the sample standard deviation, a multiplier and the side. The IQR method uses the distance between the 25th and 75th percentiles. A value exactly on the boundary stays inside.
3. Under **Threshold reference**, choose **Training range**. Enter an inclusive start and exclusive end in UTC. The reference uses available measurements before filtering. To exclude flagged rows, the reference must fit within training. The all-values option is for descriptive inspection.
4. Enter **Reason for flagging**, click **Add flag** and **Apply and save variables/filters**. Review the saved thresholds and rows. Creating a flag alone does not remove any observations.
5. For a documented exclusion, use **Filters → Exclude a reviewed flag**, identify the reviewed flag, supply the reason and click **Add filter**. Reapply and inspect **Before/after audit by filter**. For fixed engineering limits, use the corresponding minimum or maximum filter. Review the final sample on the time axis.
6. To repair an older reference, set the two dates and choose **Revise the reference for an existing flag → Assign this range to the flag**. Reapply the recipe. Existing archived candidates remain readable. A new fit blocks an exclusion that learned from later data.

![The start is included and the end is excluded from the reference](docs/images/guide/21.png)

### Fit and compare OLS and PLS

1. Open **OLS and PLS models**. Choose the target and predictors. Start with throughput, then include justified material or production terms. Exclude signals that directly contain the target or could absorb the saving being evaluated.
2. Select **Single split** or **Explicit ranges**. Choose a chronological training period followed by validation. Check shared complete rows, the effect of missing predictors and the number of components.
3. If the later period influenced model, variable or filter selection, mark **Validation reused for model selection** and retain a fresh period for final testing. Give the candidate a unique name. Click **Fit OLS + PLS and save**.
4. Open **Results and export** and select candidates to compare. Verify the target, date range, units and exclusions first. Read the OLS screening status, including failures, unevaluated items and manual checks. PLS is reviewed separately. An application status alone does not establish programme approval.
5. Inspect predictions, residuals and bias over time. Under **Pearson matrix population**, switch between **Training**, **Validation** and **Combined descriptive sample**. Open **Displayed matrix values** for numbers. A pooled result can obscure a regime change.
6. Inspect the OLS coefficients, intervals, variance inflation and residual dependence. For PLS review components, variable importance (VIP), loadings and scores. OLS coefficient tests cannot be applied to PLS by copying the OLS calculations.
7. Under **Exclusions and rows** and **Configuration**, reconcile the saved mask and recipe. Review **Flag references before filtering**. Download the standalone HTML and XLSX. Separate workbook tabs show the training, validation and combined correlations. `Flag_References` and `Flag_Reference_Rows` document threshold inputs.

![Common training and validation settings](docs/images/guide/15.png)

![Saved candidate, status and outstanding checks](docs/images/guide/16.png)

![Selecting the correlation population and reading PLS importance](docs/images/guide/17.png)

**Reproduction check.** In the generated energy example, the IQR rule uses 79 reference measurements before filtering. Its limits are 643.75 and 975.59 MWh. The model uses 74 training days and 28 validation days. These numbers refer to the training project only.

## Regression diagnostics

### Check an influential date

1. Open **EnergyReview**. Go to **Energy analysis → Results and export**, choose **Candidate details** and enable **Review OLS regression**. PlantMV checks observations and archived predictions before rebuilding the training design.
2. Under **Observation influence**, choose the first training date sorted by Cook’s distance. Leverage indicates an unusual combination of predictors. The internally studentised residual measures how unusual the prediction error is, allowing for leverage. Cook’s distance measures how much one observation affects the fit.
3. Locate the orange point in the time trace, residual-versus-fit plot and normal quantile plot. Open **Period measurements and full ranking** and verify duration, load, maintenance and meter quality. Influence can be undefined at unit leverage or near-zero residual variance.
4. Enable **Simulate removing the selected period** and record why the date needs investigation. Compare RMSE and bias over the same later dates. Check **Validation predictions with and without removal**. This simulation leaves the stored candidate unchanged.

The generated 8 March 2026 observation spans 23 hours because of the spring clock change. Its residual is approximately −32.12 MWh and Cook’s distance is 0.601. Simulating removal lowers validation RMSE from 2.020 to 0.296 MWh/day. The local calendar day is valid. Check how the model handles operating hours before considering an exclusion.

![Selecting a training date and reviewing influence](docs/images/guide/18.png)

### Compare predictor blocks

1. Under **Block order and maximum lag**, assign production to block 1, temperature to block 2 and their interaction to block 3. Variables with the same number enter together.
2. Read **Predictor blocks**. Each step uses the complete rows for all terms. Verify counts, coefficient signs, change in training R², validation RMSE and measured-minus-predicted bias. The last step should reproduce the full model.
3. For **EnergyReview**, the validation RMSE falls from 9.512 through 6.108 to 2.020 MWh/day. If these results guide a model choice, record reuse of the validation period. Reserve fresh observations for the final assessment.

![Cumulative terms on a common population](docs/images/guide/19.png)

### Check serial dependence and save the review

1. Set **Maximum lag in periods** to 7 for a week of daily observations. Under **Residual dependence**, read elapsed hours and pair counts for each lag. Open **Continuous training sequences**. A gap breaks a sequence, and clock changes can give different durations at the same calendar lag.
2. Compare classical standard errors with HC3, which allows unequal residual variance. HAC can also account for serial dependence. This implementation requires an uninterrupted regular sequence and a lag smaller than the sample. These diagnostics leave the saved OLS tests and PLS results unchanged.
3. Choose **Download OLS diagnostics as JSON**. Keep settings, tables, dates, validation predictions and the sensitivity reason with the private project.

![Residual dependence by actual elapsed time](docs/images/guide/20.png)

## Frozen energy model

1. Create a separate project for each package version. In **Energy analysis → Frozen energy model → Import a model package**, choose the intact model ZIP in **Model package (.zip)** and click **Import package**. A successful import replaces the package in that project.
2. In **Model to apply**, keep the primary equation. Set **Data to evaluate** to **Reference included in package**. Open **Fixed coefficients and reference quality**. Compare one included and one excluded day under **Daily results**.
3. Switch to **Follow-up included in package**. Check **Included days**, **Daily data quality** and energy coverage. Use the inclusive follow-up dates to isolate an incident, then click **Entire period** to reconcile the archive.
4. Check expected mean MW multiplied by actual local hours for each day. The regression residual is measured minus predicted. Follow-up savings use adjusted reference minus measured energy. Negative days reduce the total. Nominal fractional savings uncertainty is undefined if total savings are zero or negative.
5. Open **Check against archived results**. Reconcile included dates, observed MWh, adjusted MWh and savings, in that order. Compare the difference with the displayed tolerance. Review **Monthly results** and set **Days in table → All days** before **Export daily results (CSV)** to include exclusions.

![Frozen package, equation and evaluation period](docs/images/guide/22.png)

For a tariff estimate, convert the energy difference from MWh to kWh and multiply by the rate in the package. An exact replay establishes agreement with the package over the selected dates. Attribution of a change to an intervention requires additional evidence.

## Worked plant studies

The following studies use a private 2025 reference dataset with hourly and daily observations. Public examples use generic names for the facility, equipment and files. The data owner can reproduce the results locally. Keep the archive, generated files and measured results in private storage. The [local study script](examples/local_reference.py) reads two reference CSVs directly from the ZIP. Give it an existing archive and a new output directory outside the checkout. Replace the example paths with your own. You can rename the ZIP without changing its contents. Preserve the original member names and source columns. The script generates English table and column names for use with this guide.

```sh
uv run --no-sync python examples/local_reference.py "/private/path/reference_2025.zip" "/private/path/reference-review"
```

| Private output | Use |
|---|---|
| `hourly.csv` | Energy preparation, hourly predictors and eligibility |
| `daily.csv` | Accepted daily observations for correlation and PCA |
| `grade_phases.csv` | Four hourly readings per eligible grade sequence |
| `correlations.csv` | Raw, rank and partial results for three populations |
| `coverage.csv` | Representation and later masked errors for each measurement |
| `contrasts.csv` | Paired mean difference, confidence limits and p-value |

### Does composition improve the energy baseline?

1. Load `hourly.csv` in **Energy analysis → Data and preparation**. Use `timestamp_utc` and `interval_end_utc` as explicit interval bounds, UTC as source time, `America/Toronto` as plant time, midnight for day start and full coverage (1.00). Set `site_mw` to mean interval power in MW and request daily MWh.
2. Aggregate `Q`, `QS`, `V`, `D` and `eligible` by mean. The archive contains one-hour intervals. `QS` is hourly load times the fraction of one feedstock component. Multiplying the two daily means can produce a different result. Save the preparation.
3. Add a **Minimum** filter of 1 on `eligible`. Record reuse of the historical cohort and apply the filter. For an optional IQR review, use the half-open interval from 1 January 2025 05:00 UTC to 1 October 2025 04:00 UTC. Retain flagged days and compare the threshold reference count with the filtered training count.
4. Fit `target_energy_mwh` against `Q`, `QS`, `V` and `D` in this order with two PLS components. Start validation on 1 October 2025 at 04:00 UTC, local midnight. Mark validation as reused. The daily OLS fit has a free intercept. The frozen equation scales predicted power by the actual duration of each day.
5. Assign one term per block. Compare the change in RMSE with the direction of bias. Review the most influential day and the 24-hour residual correlation. An improvement in predictive error does not measure energy savings.

### Does process flow add information beyond load and speed?

1. Import `daily.csv` with `local_date` as the local calendar date. Create disjoint groups before and from 1 October 2025. Under **Statistical studies → Correlation**, select flow `D` and daily energy `Y`, controlling for load `Q` and speed `V`.
2. Run on each group and then on all dates. Compare counts and values with `correlations.csv`. Check the residual scatter for clusters by grade. A strong pooled correlation can be driven by operating conditions shared by both signals.
3. Fit a two-component PCA on `Q, QS, V, D, Y` using the earlier group. Hold back the later group for masked reconstruction. Compare the per-variable table with `coverage.csv`. Evaluate energy errors in MWh/day and speed errors in m/min. Rank comparisons based on raw errors across different units are misleading.

### Does site power change after a grade transition?

1. Import `grade_phases.csv` with `period_start_utc` as the clock. Each run begins at a documented change between consecutive hours. The first eight hours must have continuous, eligible readings of the same grade. Phase 0 covers hours 1–2 and phase 1 covers hours 7–8.
2. Choose **Statistical studies → Trials and events → Compare campaigns**, **Paired or repeated**, condition `phase`, pair ID `campaign`, order 0 then 1 and outcome `site_mw` in MW. Use **Mean** and leave **Rank tests** off.
3. Click **Show results**. Compare phase 1 minus phase 0 with `contrasts.csv`. Check complete pairs and the interval around the difference. Investigate short runs omitted by design and changes of load within each pair before drawing a process conclusion.

### Are two historian power channels independent?

1. In the hourly historian workbook, inspect the signal status sheet and then the hourly averages. Check each channel’s units, equation and measurement boundary. Use the UTC start and end columns to verify uniqueness, spacing and interval length.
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

For additional exercises, open **Training exercises** from the sidebar. Contributors should review the statistical contract and architecture guidelines in the project documentation before changing model behaviour.
