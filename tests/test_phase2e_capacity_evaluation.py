import numpy as np
import pandas as pd
from scripts.phase2e_capacity_evaluation import capacity_table, add_safe_interactions, metrics

def test_capacity_table_captures_top_k_events_and_lift():
    y=np.array([1,0,1,0,0,1,0,0,0,0])
    p=np.array([.9,.8,.7,.6,.5,.4,.3,.2,.1,.01])
    rows=capacity_table(y,p,"m")
    top10=rows[0]
    assert top10["applicants_reviewed"]==1
    assert top10["events_captured"]==1
    assert top10["precision_at_capacity"]==1
    assert top10["recall_at_capacity"]==1/3

def test_application_ratios_only_created_when_sources_exist():
    x=pd.DataFrame({"AMT_CREDIT":[100.,200.],"AMT_INCOME_TOTAL":[50.,100.]})
    result,names=add_safe_interactions(x)
    assert names==["CREDIT_TO_INCOME"]
    assert result["CREDIT_TO_INCOME"].tolist()==[2.,2.]

def test_metrics_returns_expected_probability_metrics():
    result=metrics(np.array([0,0,1,1]),np.array([.1,.2,.7,.8]))
    assert result["pr_auc"]==1.0
    assert result["roc_auc"]==1.0
