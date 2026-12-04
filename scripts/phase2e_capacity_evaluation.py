"""Phase 2E: capacity-based evaluation, benchmark and feature ablations.

All experiments use only the reconstructed Phase 1 development pool. The prior
Phase 1 holdout and Kaggle test are not used. This script is diagnostic and does
not promote a production model or approve a lending policy.
"""
from __future__ import annotations
import hashlib, json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

try:
    from .phase2_lightgbm_diagnostics import (
        BASE_PARAMS, BUCKET, TRAIN_KEY, build_pipeline, phase2_development_indices,
        replace_infinite_values,
    )
except ImportError:
    from phase2_lightgbm_diagnostics import (
        BASE_PARAMS, BUCKET, TRAIN_KEY, build_pipeline, phase2_development_indices,
        replace_infinite_values,
    )

SEED=20261206
FOLDS=3
CAPACITIES=(0.01,0.02,0.05,0.10,0.20)
SEGMENTS=("NAME_CONTRACT_TYPE","NAME_INCOME_TYPE","NAME_EDUCATION_TYPE","ORGANIZATION_TYPE","CODE_GENDER")
MIN_SEGMENT_N=500
FEATURE_FAMILIES={
 "external_sources":("EXT_SOURCE",),
 "bureau":("BURO_","BUREAU_","CREDIT_ACTIVE","CREDIT_CURRENCY","CREDIT_TYPE"),
 "previous_applications":("PREV_","PREVIOUS_"),
 "pos_cash":("POS_","POS_CASH"),
 "installments":("INSTAL_","INSTALLMENT"),
 "credit_card":("CC_","CREDIT_CARD"),
}

def s3_client():
    for key in ("AWS_ACCESS_KEY_ID","AWS_SECRET_ACCESS_KEY","R2_ENDPOINT_URL"):
        if not os.getenv(key): raise RuntimeError(f"Missing R2 setting: {key}")
    return boto3.client("s3",endpoint_url=os.environ["R2_ENDPOINT_URL"],region_name="auto")

def metrics(y,p):
    return {"pr_auc":float(average_precision_score(y,p)),
            "roc_auc":float(roc_auc_score(y,p)),
            "brier":float(brier_score_loss(y,p)),
            "log_loss":float(log_loss(y,np.clip(p,1e-7,1-1e-7)))}

def capacity_table(y,p,model_name):
    y=np.asarray(y,dtype=np.int8); p=np.asarray(p,dtype=float)
    order=np.argsort(-p,kind="stable"); total=int(y.sum()); n=len(y); rows=[]
    for fraction in CAPACITIES:
        k=max(1,int(np.ceil(n*fraction))); idx=order[:k]; events=int(y[idx].sum())
        rows.append({"model":model_name,"capacity_fraction":fraction,"capacity_percent":100*fraction,
          "applicants_reviewed":k,"events_captured":events,
          "precision_at_capacity":float(events/k),
          "recall_at_capacity":float(events/total) if total else None,
          "lift_vs_prevalence":float((events/k)/(total/n)) if total else None,
          "random_expected_events":float(k*total/n),
          "incremental_events_vs_random":float(events-k*total/n)})
    return rows

def segment_table(x,y,p,model_name):
    rows=[]
    for col in SEGMENTS:
        if col not in x: continue
        values=x[col].astype("string").fillna("__MISSING__")
        for level,idx in values.groupby(values).groups.items():
            ix=np.asarray(list(idx),dtype=int)
            if len(ix)<MIN_SEGMENT_N: continue
            yy=np.asarray(y)[ix]; pp=np.asarray(p)[ix]
            rows.append({"model":model_name,"segment_feature":col,"segment":str(level),"n":len(ix),
              "positive_rate":float(yy.mean()),"mean_predicted_probability":float(pp.mean()),
              "calibration_gap":float(pp.mean()-yy.mean()),
              "brier":float(brier_score_loss(yy,pp)),
              "pr_auc":float(average_precision_score(yy,pp)) if np.unique(yy).size==2 else None,
              "roc_auc":float(roc_auc_score(yy,pp)) if np.unique(yy).size==2 else None})
    return rows

def add_safe_interactions(frame):
    x=frame.copy()
    pairs=(("AMT_CREDIT","AMT_INCOME_TOTAL","CREDIT_TO_INCOME"),
           ("AMT_ANNUITY","AMT_INCOME_TOTAL","ANNUITY_TO_INCOME"),
           ("AMT_CREDIT","AMT_ANNUITY","CREDIT_TO_ANNUITY"),
           ("AMT_GOODS_PRICE","AMT_CREDIT","GOODS_TO_CREDIT"))
    made=[]
    for a,b,name in pairs:
        if a in x and b in x:
            den=pd.to_numeric(x[b],errors="coerce").replace(0,np.nan)
            x[name]=pd.to_numeric(x[a],errors="coerce")/den
            x[name]=x[name].replace([np.inf,-np.inf],np.nan)
            made.append(name)
    return x,made

def run_cv(x,y,kind,folds):
    pred=np.full(len(y),np.nan,dtype=float)
    for fold,(tr,va) in enumerate(folds,1):
        if kind=="logistic":
            # Reuse the identical fold-local imputing/one-hot pipeline, replacing
            # only the estimator. No validation rows influence preprocessing.
            from sklearn.pipeline import Pipeline
            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import OneHotEncoder,StandardScaler
            from sklearn.linear_model import LogisticRegression
            numeric=x.select_dtypes(include=["number","bool"]).columns.tolist()
            categorical=[c for c in x.columns if c not in numeric]
            num=Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),
                          ("scale",StandardScaler(with_mean=False))])
            cat=Pipeline([("imputer",SimpleImputer(strategy="most_frequent",keep_empty_features=True)),
                          ("onehot",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=50,sparse_output=True,dtype=np.float32))])
            prep=ColumnTransformer([("numeric",num,numeric),("categorical",cat,categorical)],remainder="drop",sparse_threshold=1.0)
            model=Pipeline([("preprocess",prep),("model",LogisticRegression(max_iter=300,solver="saga",C=1.0,n_jobs=2))])
        else:
            model=build_pipeline(x.iloc[tr],overrides={"reg_lambda":10.0},seed=SEED+fold)
        model.fit(x.iloc[tr],y.iloc[tr])
        pred[va]=model.predict_proba(x.iloc[va])[:,1]
        print("PHASE2E_FOLD",json.dumps({"experiment":kind,"fold":fold,"rows":len(va)},sort_keys=True))
    if not np.isfinite(pred).all(): raise RuntimeError(f"Incomplete OOF for {kind}")
    return pred

def main():
    bucket=os.getenv("R2_BUCKET",BUCKET); s3=s3_client()
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-phase2e-") as tmp:
        path=Path(tmp)/"train.parquet"
        s3.download_file(bucket,TRAIN_KEY,str(path))
        data=pd.read_parquet(path)
        if not {"TARGET","SK_ID_CURR"}.issubset(data): raise ValueError("Missing TARGET or SK_ID_CURR")
        if data.SK_ID_CURR.isna().any() or data.SK_ID_CURR.duplicated().any(): raise ValueError("Applicant IDs must be unique and complete")
        yall=data.pop("TARGET").astype("int8").reset_index(drop=True)
        data.pop("SK_ID_CURR")
        if set(yall.unique())!={0,1}: raise ValueError("TARGET must be binary")
        dev,_=phase2_development_indices(yall)
        x=data.iloc[dev].reset_index(drop=True); y=yall.iloc[dev].reset_index(drop=True)
        x,_=replace_infinite_values(x)
        cv=StratifiedKFold(n_splits=FOLDS,shuffle=True,random_state=SEED)
        folds=list(cv.split(x,y))
        experiments={"lightgbm_reg_lambda_10":(x,"lightgbm")}
        # Baseline comparison and predeclared feature-family ablations.
        experiments["logistic_regression"]=(x,"logistic")
        ablation_manifest={}
        for family,tokens in FEATURE_FAMILIES.items():
            cols=[c for c in x.columns if any(token in str(c).upper() for token in tokens)]
            ablation_manifest[family]=cols
            if cols:
                experiments[f"without_{family}"]=(x.drop(columns=cols),"lightgbm")
        xi,interactions=add_safe_interactions(x)
        if interactions: experiments["lightgbm_with_application_ratios"]=(xi,"lightgbm")
        predictions={}; metric_rows=[]; capacity_rows=[]; segment_rows=[]
        for name,(frame,kind) in experiments.items():
            p=run_cv(frame,y,kind,folds); predictions[name]=p
            metric_rows.append({"experiment":name,"features":len(frame.columns),**metrics(y,p)})
            capacity_rows.extend(capacity_table(y,p,name))
            segment_rows.extend(segment_table(frame,y,p,name))
            print("PHASE2E_EXPERIMENT",json.dumps(metric_rows[-1],sort_keys=True))
        metric_frame=pd.DataFrame(metric_rows).sort_values("pr_auc",ascending=False)
        cap_frame=pd.DataFrame(capacity_rows); seg_frame=pd.DataFrame(segment_rows)
        report={
          "project":"Home Credit Risk Intelligence","phase":"2E — capacity, benchmark and feature ablation evaluation",
          "run_id":run_id,"created_at_utc":datetime.now(timezone.utc).isoformat(),
          "source_artifact":TRAIN_KEY,"source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
          "development_rows":len(y),"positive_rate":float(y.mean()),
          "phase1_holdout_used":False,"kaggle_test_used":False,
          "validation":"Matched 3-fold stratified OOF on reconstructed Phase 1 development pool; preprocessing refit within each fold.",
          "capacity_metrics":"Top-k capture, precision, recall, lift and incremental events versus random review; capacity fractions are descriptive scenarios.",
          "feature_ablation_groups":{k:{"matched_columns":v,"count":len(v)} for k,v in ablation_manifest.items()},
          "interaction_features_added":interactions,
          "experiments":metric_frame.to_dict(orient="records"),
          "limitations":[
            "Repeatedly reused development data is exploratory; no independent final test is claimed.",
            "Feature-family ablations are associative diagnostics, not causal feature effects.",
            "The feature-name family matching is heuristic; inspect matched columns before interpreting an ablation.",
            "Application-level ratio features are only tested when source columns exist and are not proof of incremental value outside this cohort.",
            "No event timestamps or matured outcome dates are available in this input contract; temporal validation cannot be claimed.",
            "Subgroup metrics are descriptive and do not constitute a fairness or legal compliance assessment.",
            "No threshold or lending policy is approved."
          ],
          "decision":{"status":"evaluation_complete_model_not_yet_frozen","production_promotion":False}
        }
        report_path=Path(tmp)/"phase2e_report.json"; report_path.write_text(json.dumps(report,indent=2,default=str))
        cap_path=Path(tmp)/"capacity_metrics.parquet"; cap_frame.to_parquet(cap_path,index=False,compression="zstd")
        seg_path=Path(tmp)/"segment_metrics.parquet"; seg_frame.to_parquet(seg_path,index=False,compression="zstd")
        prefix=f"phase2/evaluation/runs/{run_id}"
        for p in (report_path,cap_path,seg_path):
            key=f"{prefix}/{p.name}"; s3.upload_file(str(p),bucket,key)
            if int(s3.head_object(Bucket=bucket,Key=key)["ContentLength"])!=p.stat().st_size: raise RuntimeError(f"R2 verification failed: {key}")
            print("PHASE2E_R2_OK",key,p.stat().st_size)
        for p,key in ((report_path,"phase2/evaluation/latest/phase2e_report.json"),
                      (cap_path,"phase2/evaluation/latest/capacity_metrics.parquet"),
                      (seg_path,"phase2/evaluation/latest/segment_metrics.parquet")):
            s3.upload_file(str(p),bucket,key)
            if int(s3.head_object(Bucket=bucket,Key=key)["ContentLength"])!=p.stat().st_size: raise RuntimeError(f"R2 latest verification failed: {key}")
        print("PHASE2E_SUCCESS",run_id)
        print("PHASE2E_METRICS",metric_frame.to_json(orient="records"))
        print("PHASE2E_CAPACITY_TOP5",cap_frame.query("capacity_fraction == 0.05").to_json(orient="records"))
        print("PHASE2E_DECISION",json.dumps(report["decision"],sort_keys=True))
if __name__=="__main__": main()
