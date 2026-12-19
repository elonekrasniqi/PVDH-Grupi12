# Phase III: Power BI Visualisation

Project file: `PVDH_Fraud_Analytics.pbix` (Power BI Desktop, December 2026 version or newer).

The report has nine pages. It visualises the synthetic card-fraud dataset used in Phases I and II
(about 400,000 transactions, 21.54% fraud).

## Pages

| # | Page | What it shows | Source |
|---|------|---------------|--------|
| 01 | Smart Banking Analytics | Overview: totals, fraud rate, fraud by country, merchant category and hour of day, with filters | Integrated dataset (Phase I) |
| 02 | Multivariate Data Exploration | Scaled features plotted together: scatter plots coloured by fraud, fraud by device, customer behaviour | Transformed and normalised dataset (Phase I) |
| 03 | Outlier Detection Analysis | Isolation Forest vs LOF, agreement between methods, parameter sensitivity | Phase II outlier reports |
| 04 | The Raw Truth | Row funnel from raw to training set, missing values and how they were filled, format fixes | Phase I reports |
| 05 | The Outlier Verdict | Z-score and IQR suspects, reviewed outliers, fraud cases at risk, integrity checks | Phase II outlier summary |
| 06 | Sampling Strategies & Imbalance | Fraud rate and mean amount by sampling method, class balance before and after oversampling | Phase I sampling report, SMOTE and ADASYN reports |
| 07 | SMOTE vs ADASYN Impact | Precision, recall and F1 by training data, precision/recall trade-off, missed frauds vs false alarms | SMOTE and ADASYN evaluations |
| 08 | Fraud Geography & Data Cube | Fraud by country, merchant category and channel, country by channel data cube | Aggregates (Phase I), data cube (Phase II) |
| 09 | Feature Relationships & PCA | PCA explained variance and loadings, feature importance, Pearson vs Spearman, strongest feature pairs | Phase I and II feature reports |

## How it covers the assignment

- **Visualisation by data type:** categorical (country, merchant category, channel, device), numeric (scatter plots, amounts, scaled features), time (fraud by hour of day) and hierarchical or grouped (data cube, treemap, funnel).
- **Static and interactive:** every chart is static on its own. Filters (country, merchant category, date, risk group, sampling method) and clicking a chart to cross-filter the others make the pages interactive.
- **High-dimensional data:** PCA (scree plot and loadings), feature importance, correlation pairs and multivariate scatter plots.

## Opening the project files

The report was built as a Power BI Project (`.pbip`). The folder `PVDH_Fraud_Analytics.Report` holds the pages and charts,
and `PVDH_Fraud_Analytics.SemanticModel` holds the tables and calculations.

1. Run `git lfs pull` so the dataset files are the real data and not Git LFS placeholders.
2. Open `PVDH_Fraud_Analytics.pbip` in Power BI Desktop.
3. If the data does not load, go to Home > Transform data > Edit parameters and set `DataFolder` to the full path of the `dataset` folder, ending with a backslash.
4. Save as `.pbix` (File > Save as, type "Power BI files").

## Data sources

Large files (read through the `DataFolder` parameter): `phase_1/4A_INTEGRATED_DATASET.csv`,
`phase_1/8A_TRANSFORMED_NORMALIZED_DATASET.csv`, `phase_2/2E_MULTIVARIATE_OUTLIER_RESULTS.csv`,
`phase_2/6A_PARAMETER_SENSITIVITY_REPORT.csv`, `phase_2/6D_ENSEMBLE_OUTLIER_REPORT.csv`.

Small summary tables (pages 04 to 09) have their values stored inside the report, taken from the Phase I and II report files
(missing values, format fixes, sampling, SMOTE and ADASYN, outlier summary, country and merchant aggregates, data cube, PCA and correlation pairs).