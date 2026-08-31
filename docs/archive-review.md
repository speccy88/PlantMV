# Review of the Supplied `model.zip` Archive

## Finding

The archive contains substantial statistical research, datasets, reports, PI extraction code, and many successive model-selection scripts. It is a strong evidence base, but it is not yet a maintainable application.

The correct migration strategy is to reuse verified behavior and parity examples while replacing the version-chain script architecture with small tested modules.

## Strong reusable assets

| Asset | Prototype use |
| --- | --- |
| PI dictionaries and tag aliases | seed column descriptions and target mapping |
| hourly/daily datasets | development fixtures outside source control |
| existing OLS results | parity evidence for Feature 003 |
| lag/retention/recipe experiments | requirements evidence for Feature 002 and later Feature 007 |
| Hydro-Québec compliance report | statistical-contract source |
| PI Web API client | later Feature 008 adapter behavior |
| historical reports and tables | export and comparison references |

## Confirmed target evidence

The archive maps the whole-site target around:

- `dlb.pi.jiw-tot-9000/PLOT`;
- alias `MW_INST_CONSOMME_USINE`;
- daily derived target `Y_site_MWh_j`.

Historical calculations treated the tag as MW and often approximated daily MWh with average MW multiplied by 24. Feature 001 replaces that shortcut with declared interval semantics and actual duration.

## Existing capability worth preserving

The archive already calculates or explores:

- OLS with intercept;
- R², adjusted R², RMSE, and CV(RMSE);
- t-statistics, p-values, VIF, and Durbin-Watson;
- chronological holdout metrics;
- FSU and minimum detectable savings;
- daily/hourly/weekly aggregation;
- lags, rolling averages, and derived variables;
- candidate search and report tables.

## Issues corrected by the staged architecture

- fixed UTC−5 conversion and 24-hour-day assumptions;
- duplicated logic across V1–V16 scripts;
- hard-coded filters and file paths;
- absent project schema and tests;
- approximate p-value fallbacks;
- candidate-search pressure toward overfitting;
- lack of a usable GUI;
- prior treatment of PLS as exploratory only.

## Migration use by feature

1. Feature 001: use sanitized timestamp/power examples and expected daily energy.
2. Feature 002: translate only the most-used lag/formula/filter patterns into structured recipes.
3. Feature 003: freeze one OLS parity dataset and add a synthetic correlated-X dataset for OLS/PLS comparison.
4. Feature 004: reuse report/table ideas, not old script control flow.
5. Later features: reuse FSU, PCA/PLS, PI, and candidate-search evidence only when authorized.

## Do not copy into source control

- real PI credentials;
- full plant datasets;
- large generated output histories;
- version-numbered scripts as production modules;
- sensitive report exports.
