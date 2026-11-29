import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location("extra",Path(__file__).resolve().parents[1]/"src/phase_2/6_2_ensemble_outlier_detection.py")
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def sample():
    u=pd.DataFrame(dict(transaction_id=['a','b'],is_fraud=[0,1],amount_z_outlier=[0,1],amount_iqr_outlier=[0,1]))
    m=pd.DataFrame(dict(source_row=[0,1],transaction_id=['a','b'],is_fraud=[0,1],isolation_forest_outlier=[0,1],lof_outlier=[0,1]))
    return u,m

def test_votes():
    r,s=mod.analyze(*sample())
    assert r.agreement_score.tolist()==[0,4]
    assert s.rows.sum()==2 and s.fraud_count.sum()==1

def test_alignment():
    u,m=sample()
    with pytest.raises(ValueError): mod.analyze(u,m.iloc[::-1])
