# PlantMV browser guide

[Open PlantMV on GitHub Pages](https://speccy88.github.io/PlantMV/) · [Compare two example grades](https://speccy88.github.io/PlantMV/?groups=grade#compare) · [View their PCA biplot](https://speccy88.github.io/PlantMV/?groups=grade#pca)

The application opens a simulated process trial. It runs in a browser with JavaScript enabled. No Python installation, account or GPU is required. Use **EN** or **FR** in the top bar to switch languages. On a phone, open the menu at the upper left. The disk and upload icons open **Save project** and **Import data**.

![Process overview with power, specific energy, process load and vibration](docs/web/overview.png)

## Explore the example

1. Open **Overview**. The example contains 64 campaigns with 24 readings each, sampled every 15 minutes. The 1,536 observations cover 16 days starting January 1, 2025 UTC. The original simulated trial variables are supplemented with simulated average power in MW and temperature in °C.
2. Choose **Specific energy**. The trend and histogram both switch to `kwh_t`. Choose **24 h**, **7 days** or **All** to change the overview window. The overview cards display averages. The trend legend indicates when consecutive observations have been averaged for display.
3. Drag horizontally on a line chart to zoom. Use the reset arrow to return to the full chart. Tap a series name to hide or show it when multiple series are present. Download a PNG using the icon beside the legend.
4. Open **Worksheet** to inspect source values. Search and sort affect the worksheet and its CSV export. **Filters** changes the rows used across analyses. The print button opens the browser print dialog, which can save a PDF where supported. Use CSV for full tables that extend beyond the printed page.

## Import data and manage projects

1. Save the current work before opening another file. **Save project → Save in browser** creates a named IndexedDB copy. Use **Projects** to reopen or delete it. **Download JSON** produces a portable PlantMV Web project with source rows, filters, derived column definitions and analysis settings.
2. Choose **Import data** or paste delimited text. Use unique column names in the first row, one interval or observation per row and explicit ISO timestamps such as `2025-01-01T00:00:00-05:00`. Unzoned ISO times are interpreted as UTC. Imported dates in the detected time column are normalized to UTC.
3. Choose **Preview** and verify the columns, then **Open**. In **Worksheet**, check the time column, missing counts and distinct values. Add a display name and unit in **Variable dictionary**. These labels do not convert numbers. Use the source-unit setting in the energy analysis to convert measurements.
4. To restore a downloaded project, use **Import data** and select the project JSON. To return to the original example, choose **Projects → Load example**. Switching projects replaces the current in-memory worksheet.

| File | Import details |
| --- | --- |
| CSV, TSV, TXT | Automatic or explicit separator. Semicolon and tab files can contain decimal commas. Choose the text encoding when necessary. |
| XLSX | Enter the worksheet number starting at 1. Use a rectangular table with values saved in the workbook. The browser does not recalculate formulas. |
| Parquet | Flat tables supported by the bundled reader. Export an uncompressed or Snappy file if your codec is unavailable. |
| SQLite | Select a table from a complete database copy. The reader opens ordinary tables in query-only mode. Views and binary cells are unsupported. |
| JSON | Web projects only. Use the individual model panels for sensor and energy model files. |

The browser requests the static application files and simulated example. The application does not send imported data to GitHub or a model service. Project copies are saved only when requested and are accessible to apps on the same browser origin. Clearing site data removes saved browser copies. Keep exported JSON and CSV files private. A project JSON contains the original rows, including rows excluded from analysis. For sensitive work, serve the files on an approved isolated origin.

## Prepare a worksheet

1. In **Prepare data**, set **A** to `power_mw`, **Operation** to **Trailing mean** and **Rows** to 4. Name the column `power_hour` and select **Create column**. In this regularly sampled example, four rows span one hour. The first three rows have no complete window.
2. Inspect **Worksheet**. Return to **Prepare data** to try lag, difference, log, square, scaling, interpolation or arithmetic between two columns. Interpolation fills short internal gaps only. Operations use the full ordered worksheet before filtering. A window can cross a campaign boundary. Avoid interpolating future information into a predictive input.
3. Under **Row filters**, keep `grade = 1`, record the reason and select **Apply filter**. The sample now contains 768 rows. Additional conditions must all hold. Missing values are never converted to zero. Use **Remove** to restore the original rows, then **Undo last step** to remove the derived column.
4. Open **Trends & statistics**. Select signals and enable **Standardize series** to compare different units. Group by `grade` to examine quartiles, missing readings and IQR flags within each grade. Export the selected series or summary to CSV.

## Highlight observations across plots

Open [Trends & statistics](https://speccy88.github.io/PlantMV/#trends) and enable **Stacked plots**. Each panel shows a different signal on a shared time axis.

1. Select a colour in the **Highlight** toolbar. Tap a point or drag across a time range. Every selected row receives the same colour on each linked signal. Choose a second colour to mark another interval. If groups overlap, the most recent colour takes precedence.
2. For precise selections, choose **By value**, set the variable to `grade`, select **=**, enter `1`, choose a colour and click **Apply**. With no filters, that group contains 768 rows. You can also select a range of measurements, a UTC interval or missing values. On **Worksheet**, choose a colour, click a row and Shift-click a second row on that page to mark the range.
3. Choose **Inspect** to return to zoom mode. In stacked plots, zooming one chart updates the others. Review **Highlighted observations** for means in the original units and differences from the unmarked rows.
4. Click **Open PCA scores**. On the score plot, choose another colour and drag a rectangle around a cluster. The standardized measurements update immediately. Click a single point to inspect its contributions. **Mean measurements by group** compares that colour to the remaining complete PCA observations.
5. Use **Erase** and drag to remove a group from a region. **Undo** reverses the last edit and **Redo** reapplies it. Making a new edit removes the redo history. **Clear all** clears all group assignments, including hidden rows. The toolbar CSV includes all marked source rows. Save the project to preserve assignments across sessions.

Highlights follow the original input row, including when two readings have identical timestamps. Filtering hides out-of-scope rows while retaining their colours. PCA and predictive models display only the observations eligible for those calculations. Selections do not exclude data or refit models. A point in an averaged overview trend represents a block of rows. Use **Trends & statistics** for individual readings.

![Stacked time series with two highlighted sets of observations](docs/web/marked.png)

![PCA score plot with the corresponding observations marked on three signals](docs/web/selection.png)

## Compare two groups of observations

[Open the grouped example](https://speccy88.github.io/PlantMV/?groups=grade#compare) to start with the two simulated grades highlighted. Use the following steps for another worksheet.

1. Choose **By category**. Select a column with two to five distinct nonmissing values. Check the counts and click **Assign colours**. This replaces the previous groups and names across the whole worksheet, including rows hidden by filters. Missing categories remain unmarked. Use **Undo** to restore the previous assignments.
2. Select **Groups** to give the colours names such as “Reference run” and “Trial run”. Use **Focus on** to inspect a single group. The worksheet displays that subset and its CSV export follows the displayed selection. Linked scatter plots isolate its points while time plots retain the other observations for context. **Show all** restores the full display. Focus leaves model fits, descriptive statistics and the comparison population unchanged.
3. Open **Compare groups**. Choose a comparison group and a reference group. Unmarked rows can serve as either group. **Swap** reverses the direction of the differences.
4. Select a bar in **Ranked differences**. Each bar shows the comparison mean minus the reference mean, divided by the sample standard deviation of that variable across all filtered worksheet rows. This places variables measured in different units on one scale. A dash indicates an unavailable estimate. Review the counts and missing values for each variable.
5. Interpret the two box plots on their shared scale. The boxes span the middle half of each group. Whiskers extend to the minimum and maximum. Select **Open in Trends** to check when a difference occurred or download **Comparison** as CSV for the complete table.

![Grade comparison with ranked differences and specific energy distributions](docs/web/grade-comparison.png)

The two example grades have 768 observations each. For `kwh_t`, grade 1 averages 1,571.77 and grade 0 averages 1,530.30, a difference of 41.47 kWh/t. The grouping column itself separates the groups by definition. These descriptive differences can also reflect load, time or campaign composition. For an analysis with campaigns as independent units, see [Compare operating trials](#compare-operating-trials).

## Compare signals and delays

1. In **Correlations**, choose `load` for X and `kwh_t` for Y. Check `vibration` as the control. With all 1,536 rows the Pearson correlation is −0.2749, Spearman is −0.3188 and partial Pearson is −0.2757. The upper display uses the same complete rows for all three coefficients.
2. Select a cell in **Pairwise correlations** to inspect its scatter plot. Each matrix cell uses its own valid pairs. Hover to see N. For wide data, choose X and Y to bring those variables into the 14-column display.
3. Under **Lag correlations**, choose the maximum number of rows in either direction and select **Calculate**. Positive lag pairs X with a later Y. Check spacing and campaign boundaries before inferring a delay. A correlation does not establish a causal effect.
4. The default calculation uses double precision on the CPU. **WebGPU (FP32)** runs a parallel calculation on compatible devices. It falls back to CPU when unavailable and recomputes the selected peak on CPU. For nearby peaks, repeat the full scan in double precision. CSV exports include the lag, usable pair count, coefficient and engine.

## Compare operating trials

1. Open **Operating trials** and keep **Independent campaigns**. Set campaign to `campaign`, condition to `configuration`, outcome to `kwh_t`, aggregation to **Mean**, reference to 0 and comparison to 1.
2. Each of the 64 campaigns has equal weight. The mean difference is about −8.295 kWh/t. Its 95% interval includes zero. The 1,536 rows are repeated measurements within these campaigns.
3. Change **Design** to **Adjust by grade and load**, with `grade` and initial `load`. Check common coverage. At load 53.5 the estimated differences are about −22.00 kWh/t for grade 0 and +5.42 kWh/t for grade 1. The pooled mean hides this difference between grades.
4. When the same block is observed under several conditions, use **Paired or repeated** with its block identifier. Use rank tests for an additional comparison, or **Ratio of sums** when a campaign metric has separate numerator and denominator columns.

![Independent campaign comparison and confidence interval](docs/web/trials.png)

## Validate alarms and predict events

1. Open **Events & alarms → Validate alarms**. Choose the timestamp, campaign, `alarm` and `event_onset` columns. Use a 15-minute interval and two-step horizon.
2. The example yields 39 detections, 29 misses and 121 false alarms. A sustained alarm is counted once. Inspect incomplete windows and the eligible exposure before comparing false alarm rates.
3. Switch to **Predict an event**. Use `vibration` as the predictor and hold out later campaigns. Compare the logistic model against the baseline, inspect probability calibration and check recall and precision at the chosen threshold. Keep predictors limited to information available at the decision time.

![Alarm timing and validation results](docs/web/events.png)

## Fit a PCA reference

1. Open **PCA monitoring**. Choose `load`, `kwh_t` and `vibration`. Set **Components** to 2. Keep a later period for validation and select **Fit PCA**.
2. Examine the score plot and loadings. Hotelling’s T² locates extreme scores within the fitted subspace. Squared prediction error measures departures from that subspace. Review flagged observations and their contributions before assigning a process cause.
3. Check variance coverage for each sensor. Masked validation hides a measurement before reconstructing it. Choose a sensor under **Reconstruction** to see where errors occur. Export the scores and review the time sequence.

![PCA reference settings and validation](docs/web/pca.png)

## Read a linked PCA biplot

[Open the example biplot](https://speccy88.github.io/PlantMV/?groups=grade#pca) to see the two grades in the same coordinate system. The example links configure the bundled demonstration on initial load. For your own file, fit at least two components in **PCA monitoring**.

1. Under **Observation scores**, change **View** to **Biplot**. Choose two distinct components. A point represents one complete observation and an arrow represents a measured variable.
2. **Scores and weights** pairs the score coordinates with eigenvector weights. **Standardized scores and correlations** divides each score by its reference standard deviation and rescales each arrow to the corresponding correlations. Equal plot scales keep the angles interpretable.
3. Select the **Variable vector** or its label. Change **Arrow scale** to enlarge short arrows. The two-axis estimate accounts for that display multiplier. Select an observation to review each measurement, its two-component estimate and the difference in reference standard deviation units. The remaining components can explain part of that difference.
4. Enable **95% reference contour** to show the empirical 95th percentile of the reference distances in the displayed standardized plane. Use the separate T² and SPE charts to review monitoring limits.
5. Select a highlight colour and activate **Lasso**. Trace a loop around the points of interest using a mouse or touch. The linked signal trends update immediately. Switch off **Lasso** for a rectangle, select **Erase** to remove marks or return to **Inspect** to examine individual readings. Changing the selected arrow leaves group membership unchanged.
6. Use the download icon to save the rendered plot as PNG, or **Vectors** for the numerical coordinates in CSV.

![PCA biplot showing variable vectors, two grade groups and an empirical reference contour](docs/web/biplot.png)

## View loading charts

1. Open [PCA monitoring](https://speccy88.github.io/PlantMV/#pca) and retain at least two components for the variable map. Under **Observation scores**, choose X and Y. The **Variable loadings** chart uses the same axes. A one-component fit provides the signed bars and a score trend.
2. Choose **Eigenvector weights** to see the coefficients applied to standardized signals. Switch to **Correlation loadings** to see correlations with the component scores. The reference correlation for variable *j* and component *k* is the eigenvector weight multiplied by the square root of the component eigenvalue.
3. Choose a component for the ranked bars. Click an arrow or bar to display its weight, correlation and contribution. On the demo, `load` and `kwh_t` point in opposite directions on PC1. The sign of a component can flip without changing the relationships between variables.
4. Click **Open in Trends** to inspect the selected signal. Variable selection leaves the coloured observations intact. Use **Save loading chart** for SVG and **Ranked loadings** for CSV.
5. For partial least squares, open **Predictive models**, fit a model and expand **PLS components**. Select the component and choose **X loadings** or **X weights**. The signed bars rank predictors by absolute magnitude. The table also shows the response loading.

![PCA correlation circle and ranked signed loadings](docs/web/loadings.png)

## Fit and reuse a soft sensor

1. Go to **Predictive models**. Set the target to `kwh_t`, select `load` and `vibration`, reserve the last 20% and click **Compare models**. Ordinary least squares (OLS), Ridge and partial least squares (PLS) use the same complete observations and chronological split.
2. Compare validation RMSE, bias, R² and Durbin–Watson. The example has weak validation performance with these two predictors. Add `grade` and `configuration` and rerun to examine the incremental contribution. If choosing predictors using this comparison, reserve a separate later period for final assessment.
3. Review the coefficients, residuals, predictor blocks and influential rows. Choose a fitted method and click **Save soft sensor**. To score another file, open its worksheet, expand **Apply a saved soft sensor** and load the JSON. Predictor names, units and preprocessing must agree.

![Regression model comparison](docs/web/models.png)

## Forecast a measurement

1. In **Forecasts**, choose a regularly sampled signal and set the sampling interval, forecast horizon and history length. Use the campaign field when histories should stop at run boundaries.
2. Compare persistence, seasonal persistence when enabled and direct Ridge regression on common forecast origins. Set the publication delay if an additional signal arrives late.
3. Review the error by horizon. Future estimates use the available complete history. Export the forecast records separately from the validation results.

## Monitor values and residuals

1. In **Monitoring**, select **Individual measurement** and choose a signal. Define an earlier reference period. Use automatic limits or enter a lower limit, upper limit or both.
2. Click **Apply monitoring**. Examine individual flags, the exponentially weighted moving average (EWMA), two-sided cumulative sums (CUSUM) and consecutive episodes. Missing readings remain indeterminate. The default reference limits are exploratory and require review against the process.
3. For **Prediction residual**, load the saved sensor, confirm that its training predates monitoring, then inspect measured minus predicted values. Export flagged observations for investigation.

![Measurement monitoring with a fixed reference](docs/web/monitor.png)

## Estimate adjusted energy savings

1. In **Energy M&V**, use `timestamp`, `power_mw`, MW power, interval start, 15 minutes, America/Toronto and daily periods. Choose `load` as the predictor, OLS as the baseline and leave the first follow-up date blank. Click **Calculate**.
2. Assess interval coverage. The example uses UTC boundaries, so partial local days occur at the ends. Five complete follow-up days yield 1,868.08 MWh measured and 1,877.35 MWh adjusted. The difference is 9.27 MWh of simulated savings. This example demonstrates the arithmetic only.
3. For your own data, confirm whether each entry represents power or interval energy. Convert cumulative meter registers to interval differences before importing. Set the actual interval convention and check coverage, time zone, daylight-saving days and exclusions. Use up to four predictors. Record a reason for exclusions.
4. Choose **Save fixed model (.json)** to freeze the baseline and **Open fixed model (.json)** to apply it to compatible data. Confirm the reference dates and unit definitions. The web energy format is separate from desktop ZIP packages.

![Energy baseline and follow-up coverage](docs/web/energy.png)

## Browser scope

The site uses browser memory for calculations. Very large tables and wide models can exhaust the available memory, particularly on phones. Model fitting supports up to 32 selected variables. The browser can apply supported saved neural soft sensors. Use the Python application for neural network training, advanced multi-signal or checkpoint-based forecasting, full PCA investigation tools and desktop project archives. No live historian, credentials or facility data are included.

## Run and verify locally

The source is in `web/` on the same repository's `main` branch. The static site uses relative asset paths. It needs HTTP or HTTPS for ES modules and WebAssembly. From the repository root run the following and open [the local site](http://localhost:8080/).

```sh
python -m http.server 8080 --bind 127.0.0.1 --directory web
```

Use Node.js 24 for the numerical tests. The optional browser check uses Python with Playwright and Chromium. Set `CHROMIUM` to an existing binary to override Playwright's default. Set `CHECK_WEBGPU=1` to require the software WebGPU comparison on a compatible Chromium installation.

```sh
node --test web-tests/*.test.mjs
python -m pip install playwright
python -m playwright install chromium
python web-tests/browser.py
```

The XLSX and Parquet readers are bundled locally. See [reader licences](web/NOTICE.txt) and [SQLite licence and rebuild instructions](web/sqlite-notice.txt). To rebuild the first bundle in a temporary directory, copy [the entry module](web-tests/readers-entry.js) there and run the following. Copy the resulting `readers.js` into `web/` and retest.

```sh
npm install --save-exact esbuild@0.28.2 read-excel-file@9.3.32 fflate@0.8.4 hyparquet@1.35.3
npx esbuild readers-entry.js --bundle --minify --platform=browser --format=esm --outfile=readers.js
```

## Update GitHub Pages

The public site serves the root of `gh-pages`. Its tree contains only the contents of `web/`, including `.nojekyll`. Preserve that boundary. Never add private datasets, saved projects, credentials or internal documentation to the public directory.

After reviewing and committing a change to `web/` on `main`, run the tests. From a clean clone, inspect the tracked file list and publish the reviewed directory with a fast-forward commit. The final push fails safely if another publisher updated the branch in the meantime.

```sh
git fetch origin main gh-pages
git ls-tree -r --name-only origin/main:web
tree=$(git rev-parse origin/main:web)
commit=$(git commit-tree "$tree" -p origin/gh-pages -m "Update PlantMV browser application")
git push origin "$commit:refs/heads/gh-pages"
```

Check the Pages run under **Actions**. Verify the public site and imported file readers after deployment.
