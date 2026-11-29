import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location("extra",Path(__file__).resolve().parents[1]/"src/phase_2/6_1_parameter_sensitivity_analysis.py")
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_metrics():
    r = mod.metrics(np.array([True,False,True]),np.array([1,0,0]),np.array([True,True,False]))
    assert r['outliers']==2 and r['fraud_share']==0.5
    assert r['jaccard_baseline']==1/3

def test_grid():
    df=pd.DataFrame(np.random.default_rng(42).normal(size=(60,len(mod.base.FEATURES))),columns=mod.base.FEATURES)
    df['is_fraud']=[0,1]*30
    r=mod.analyze(df)
    assert len(r)==13
    assert r.jaccard_baseline.between(0,1).all()
