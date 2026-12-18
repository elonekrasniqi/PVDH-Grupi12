# Phase 3 - additional Power BI reports

Existing: `vizualizimi.pbix` (Smart Banking Analytics, Multivariate Data Exploration, Outlier Detection Analysis).

New (Power BI project format, open the `.pbip` file in Power BI Desktop):

| Folder | Pages | Data |
| --- | --- | --- |
| `fraud_risk_profile/` | Fraud Geography & Data Cube; Feature Relationships & PCA | 4B country, 4E merchant category, 5D data cube, 5E PCA, 5B correlations, 10B feature importance |
| `sampling_imbalance/` | Sampling Strategies & Imbalance; SMOTE vs ADASYN Impact | 5E sampling report, SMOTE/ADASYN reports and model evaluations |

Setup: both models read the small report CSVs through one parameter, `DataFolder`
(default `C:\Users\brike\Desktop\master-fiek\PVDH-Grupi12\dataset\`). Change it under
Home > Transform data > Edit parameters if the repo lives elsewhere, then Refresh.
If Power BI asks, enable Options > Preview features > "Power BI Project (.pbip) save option" and "Store semantic model using TMDL format".
