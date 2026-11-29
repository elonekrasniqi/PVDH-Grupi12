"""Compare four primary detector votes before treatment (descriptive, not a classifier)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dataset/phase_2"

def analyze(u,m):
    if len(u)!=len(m) or not np.array_equal(m.source_row,np.arange(len(u))):
        raise ValueError("Row alignment mismatch")
    for c in ("transaction_id","is_fraud"):
        if not np.array_equal(u[c].to_numpy(),m[c].to_numpy()):
            raise ValueError(f"Alignment mismatch: {c}")
    result = m[["source_row","transaction_id","is_fraud","isolation_forest_outlier","lof_outlier"]].copy()
    for suffix,name in [("_z_outlier","zscore_outlier"),("_iqr_outlier","iqr_outlier")]:
        cols = [c for c in u if c.endswith(suffix)]
        if not cols or not u[cols].isin([0,1]).all().all(): raise ValueError(f"Invalid flags: {suffix}")
        result[name] = u[cols].any(axis=1).astype(int).to_numpy()
    flags = ["zscore_outlier","iqr_outlier","isolation_forest_outlier","lof_outlier"]
    if not result[flags+["is_fraud"]].isin([0,1]).all().all(): raise ValueError("Invalid binary flags")
    result["agreement_score"] = result[flags].sum(axis=1)
    report = result.groupby("agreement_score").is_fraud.agg(rows="size",fraud_count="sum").reindex(range(5),fill_value=0).reset_index()
    report["fraud_share"] = report.fraud_count / report.rows.replace(0,np.nan)
    return result,report

def main():
    u = pd.read_csv(OUT/"1A_UNIVARIATE_OUTLIERS_DATASET.csv",low_memory=False)
    m = pd.read_csv(OUT/"2E_MULTIVARIATE_OUTLIER_RESULTS.csv")
    result,report = analyze(u,m)
    result.to_csv(OUT/"6C_ENSEMBLE_OUTLIER_RESULTS.csv",index=False)
    report.to_csv(OUT/"6D_ENSEMBLE_OUTLIER_REPORT.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5)); ax.bar(report.agreement_score,report.fraud_share*100)
    ax.set(xlabel="Number of agreeing methods",ylabel="Fraud share (%)",xticks=range(5))
    fig.tight_layout(); fig.savefig(OUT/"6E_ENSEMBLE_ANALYSIS_PLOTS.png",dpi=150); plt.close(fig)
    print(report.to_string(index=False))
if __name__ == "__main__": main()
