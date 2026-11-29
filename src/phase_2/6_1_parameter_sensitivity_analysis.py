"""One-factor-at-a-time sensitivity analysis; does not modify baseline outputs."""
from pathlib import Path
import importlib.util
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dataset/phase_2"
spec = importlib.util.spec_from_file_location("baseline", Path(__file__).with_name("2_1_multivariate_outlier_detection.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

def metrics(flags, labels, reference):
    flags, labels, reference = map(np.asarray, (flags, labels, reference))
    n = int(flags.sum())
    fraud = int(labels[flags].sum())
    union = (flags | reference).sum()
    return dict(outliers=n, fraud_count=fraud, fraud_share=fraud/n if n else np.nan,
                fraud_recall=fraud/labels.sum() if labels.sum() else np.nan,
                jaccard_baseline=(flags & reference).sum()/union if union else 1.0)

def analyze(df):
    x = df[base.FEATURES].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(df["is_fraud"], errors="raise").to_numpy()
    if len(df) < 51 or not np.isfinite(x.to_numpy()).all() or not np.isin(y,[0,1]).all():
        raise ValueError("Need at least 51 rows, finite features and binary fraud labels")
    x = StandardScaler().fit_transform(x)
    rows = []
    for method in ("Isolation Forest", "LOF"):
        settings = [(0.05,20,200)] + [(c,20,200) for c in (.01,.03,.10)]
        settings += ([(.05,20,n) for n in (100,300)] if method == "Isolation Forest" else [(.05,n,200) for n in (10,30,50)])
        for i,(c,k,t) in enumerate(settings):
            model = (IsolationForest(n_estimators=t, contamination=c, random_state=42,n_jobs=-1) if method == "Isolation Forest" else LocalOutlierFactor(n_neighbors=k,contamination=c,n_jobs=-1))
            start = perf_counter()
            flags = model.fit_predict(x) == -1
            elapsed = perf_counter()-start
            if i == 0: reference = flags.copy()
            rows.append(dict(method=method, contamination=c, neighbors=k if method=="LOF" else None, estimators=t if method=="Isolation Forest" else None, seconds=elapsed, **metrics(flags,y,reference)))
    return pd.DataFrame(rows)

def main():
    df = pd.read_csv(base.INPUT, low_memory=False)
    report = analyze(df)
    OUT.mkdir(parents=True,exist_ok=True)
    report.to_csv(OUT/"6A_PARAMETER_SENSITIVITY_REPORT.csv",index=False)
    fig, ax = plt.subplots(figsize=(10,5))
    for method, group in report.groupby("method"):
        g = group[(group.neighbors.eq(20) | group.estimators.eq(200))].sort_values("contamination")
        ax.plot(g.contamination, g.fraud_share*100, marker="o",label=method)
    ax.axhline(df.is_fraud.mean()*100,linestyle="--",label="Dataset fraud share")
    ax.set(xlabel="Contamination",ylabel="Fraud among flagged rows (%)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/"6B_PARAMETER_SENSITIVITY_PLOTS.png",dpi=150); plt.close(fig)
    print(report.to_string(index=False))

if __name__ == "__main__": main()
