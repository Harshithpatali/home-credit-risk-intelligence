"""Phase 2F: repeated paired validation, cross-fitted calibration and frozen bundle.

All model-selection metrics use the reconstructed Phase 1 development pool only.
After selection, the winning pipeline is refit on all labelled rows. The prior
Phase 1 holdout is included only in this final refit, never in model selection.
The resulting bundle is a portfolio/demo artifact, not an approved lending model.
"""
from __future__ import annotations
import hashlib, json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import joblib
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

try:
    from .phase2_lightgbm_diagnostics import BUCKET, TRAIN_KEY, build_pipeline, phase2_development_indices, replace_infinite_values
    from .phase2e_capacity_evaluation import add_safe_interactions
except ImportError:
    from phase2_lightgbm_diagnostics import BUCKET, TRAIN_KEY, build_pipeline, phase2_development_indices, replace_infinite_values
    from phase2e_capacity_evaluation import add_safe_interactions

REPEATS, FOLDS, SEED = 5, 3, 20261207
CAL_FOLDS = 5
EPS = 1e-6
BRIER_TOL, LOGLOSS_TOL = 0.0002, 0.001

def metrics(y, p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    return {"pr_auc": float(average_precision_score(y,p)), "roc_auc": float(roc_auc_score(y,p)),
            "brier": float(brier_score_loss(y,p)), "log_loss": float(log_loss(y,p,labels=[0,1]))}

def ci(values):
    a=np.asarray(values,dtype=float); mean=float(a.mean())
    half=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return {"mean":mean,"lower":mean-half,"upper":mean+half,"confidence":.95,
            "method":"two-sided Student-t interval across five repeat-level paired deltas","n_repeats":len(a)}

def logit(p):
    p=np.clip(np.asarray(p,dtype=float),EPS,1-EPS)
    return np.log(p/(1-p)).reshape(-1,1)

def crossfit(y,p):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,dtype=float),EPS,1-EPS)
    out={k:np.full(len(y),np.nan) for k in ("sigmoid","isotonic")}
    cv=StratifiedKFold(n_splits=CAL_FOLDS,shuffle=True,random_state=SEED+1)
    for tr,va in cv.split(p.reshape(-1,1),y):
        s=LogisticRegression(C=1e6,solver="lbfgs",max_iter=2000).fit(logit(p[tr]),y[tr])
        out["sigmoid"][va]=s.predict_proba(logit(p[va]))[:,1]
        iso=IsotonicRegression(out_of_bounds="clip",y_min=EPS,y_max=1-EPS).fit(p[tr],y[tr])
        out["isotonic"][va]=iso.predict(p[va])
    if any(not np.isfinite(v).all() for v in out.values()): raise RuntimeError("Incomplete cross-fit calibration")
    return out

def calibration_slope(y,p):
    m=LogisticRegression(C=1e6,solver="lbfgs",max_iter=2000).fit(logit(p),y)
    return {"intercept":float(m.intercept_[0]),"slope":float(m.coef_[0,0])}

def main():
    for k in ("AWS_ACCESS_KEY_ID","AWS_SECRET_ACCESS_KEY","R2_ENDPOINT_URL"):
        if not os.getenv(k): raise RuntimeError(f"Missing R2 setting: {k}")
    bucket=os.getenv("R2_BUCKET",BUCKET)
    s3=boto3.client("s3",endpoint_url=os.environ["R2_ENDPOINT_URL"],region_name="auto")
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-phase2f-") as td:
        root=Path(td); source=root/"train.parquet"; s3.download_file(bucket,TRAIN_KEY,str(source))
        source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
        data=pd.read_parquet(source)
        if not {"TARGET","SK_ID_CURR"}.issubset(data): raise ValueError("Missing TARGET or SK_ID_CURR")
        ids=data.pop("SK_ID_CURR")
        if ids.isna().any() or ids.duplicated().any(): raise ValueError("Applicant IDs must be unique/non-null")
        yall=data.pop("TARGET").astype("int8").reset_index(drop=True)
        if set(yall.unique())!={0,1}: raise ValueError("TARGET must be complete and binary")
        xall,_=replace_infinite_values(data.reset_index(drop=True))
        dev,excluded=phase2_development_indices(yall)
        x=xall.iloc[dev].reset_index(drop=True); y=yall.iloc[dev].reset_index(drop=True)
        xr,ratio_names=add_safe_interactions(x)
        if not ratio_names: raise RuntimeError("No application ratio features were available")
        splitter=RepeatedStratifiedKFold(n_splits=FOLDS,n_repeats=REPEATS,random_state=SEED)
        preds={name:[np.full(len(y),np.nan) for _ in range(REPEATS)] for name in ("reg_lambda_10","ratio_enhanced")}
        fold_rows=[]
        for si,(tr,va) in enumerate(splitter.split(x,y)):
            rep,fold=si//FOLDS,si%FOLDS+1
            for name,frame,overrides in (("reg_lambda_10",x,{"reg_lambda":10.0}),("ratio_enhanced",xr,{"reg_lambda":10.0})):
                model=build_pipeline(frame.iloc[tr],overrides=overrides,seed=SEED+si+1)
                model.fit(frame.iloc[tr],y.iloc[tr])
                p=model.predict_proba(frame.iloc[va])[:,1]
                preds[name][rep][va]=p
                fold_rows.append({"candidate":name,"repeat":rep+1,"fold":fold,**metrics(y.iloc[va],p)})
            print("PHASE2F_FOLD",si+1,"/",REPEATS*FOLDS)
        repeat_rows=[]; deltas=[]
        for name in preds:
            for r,p in enumerate(preds[name],1):
                if not np.isfinite(p).all(): raise RuntimeError(f"Missing OOF predictions: {name} repeat {r}")
                repeat_rows.append({"candidate":name,"repeat":r,**metrics(y,p)})
        rf=pd.DataFrame(repeat_rows)
        for r in range(1,REPEATS+1):
            a=rf.query("candidate=='reg_lambda_10' and repeat==@r").iloc[0]
            b=rf.query("candidate=='ratio_enhanced' and repeat==@r").iloc[0]
            deltas.append({"repeat":r,**{f"{m}_delta":float(b[m]-a[m]) for m in ("pr_auc","roc_auc","brier","log_loss")}})
        prci=ci([d["pr_auc_delta"] for d in deltas])
        mean_bd=float(np.mean([d["brier_delta"] for d in deltas]))
        mean_ld=float(np.mean([d["log_loss_delta"] for d in deltas]))
        positive=sum(d["pr_auc_delta"]>0 for d in deltas)
        ratio_pass=prci["lower"]>0 and positive>=4 and mean_bd<=BRIER_TOL and mean_ld<=LOGLOSS_TOL
        selected="ratio_enhanced" if ratio_pass else "reg_lambda_10"
        selected_frame=xr if selected=="ratio_enhanced" else x
        raw=np.mean(np.vstack(preds[selected]),axis=0)
        calibrated=crossfit(y,raw)
        cal_metrics={"raw":metrics(y,raw)}
        cal_metrics.update({k:metrics(y,v) for k,v in calibrated.items()})
        cal_slopes={k:calibration_slope(y,v) for k,v in {"raw":raw,**calibrated}.items()}
        # Conservative calibration choice: sigmoid only when log loss improves,
        # Brier is within tolerance, and calibration slope/intercept improve.
        raw_m=cal_metrics["raw"]; sig_m=cal_metrics["sigmoid"]; iso_m=cal_metrics["isotonic"]
        raw_s=cal_slopes["raw"]; sig_s=cal_slopes["sigmoid"]
        sigmoid_pass=(sig_m["log_loss"]<raw_m["log_loss"] and sig_m["brier"]<=raw_m["brier"]+BRIER_TOL
                      and abs(sig_s["intercept"])<abs(raw_s["intercept"])
                      and abs(sig_s["slope"]-1)<abs(raw_s["slope"]-1))
        calibration_method="sigmoid" if sigmoid_pass else "raw"
        # Refit selected estimator on every labelled row only after model selection.
        final_x=xall.copy()
        if selected=="ratio_enhanced": final_x,_=add_safe_interactions(final_x)
        final_model=build_pipeline(final_x,overrides={"reg_lambda":10.0},seed=SEED+999)
        final_model.fit(final_x,yall)
        calibrator=None
        if calibration_method=="sigmoid":
            calibrator=LogisticRegression(C=1e6,solver="lbfgs",max_iter=2000).fit(logit(raw),y)
        bundle={"model":final_model,"calibrator":calibrator,"calibration_method":calibration_method,
                "candidate":selected,"feature_columns":final_x.columns.tolist(),
                "feature_count":int(final_x.shape[1]),"ratio_features":ratio_names if selected=="ratio_enhanced" else [],
                "model_version":run_id,"target":"TARGET","positive_class":1,
                "threshold":None,"status":"portfolio_demo_not_approved_for_lending",
                "training_rows":int(len(yall)),"training_source_sha256":source_sha,
                "selection_development_rows":int(len(y),"")}
        bundle_path=root/"home_credit_inference_bundle.joblib"; joblib.dump(bundle,bundle_path,compress=3)
        loaded=joblib.load(bundle_path)
        if loaded["feature_columns"]!=final_x.columns.tolist(): raise RuntimeError("Feature schema round-trip failed")
        sample=final_x.iloc[:5]
        p=loaded["model"].predict_proba(sample)[:,1]
        if loaded["calibrator"] is not None: p=loaded["calibrator"].predict_proba(logit(p))[:,1]
        if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise RuntimeError("Bundle smoke test failed")
        report={"phase":"2F — repeated paired candidate comparison and frozen inference bundle",
          "run_id":run_id,"source_sha256":source_sha,"development_rows":len(y),"labelled_rows":len(yall),
          "phase1_holdout_excluded_from_selection":len(excluded),"kaggle_test_used":False,
          "ratio_features":ratio_names,"repeat_metrics":repeat_rows,"paired_deltas":deltas,
          "pr_auc_delta_95pct_ci":prci,"mean_brier_delta":mean_bd,"mean_log_loss_delta":mean_ld,
          "positive_pr_auc_repeats":positive,"candidate_decision":{"selected":selected,"ratio_candidate_passed":bool(ratio_pass),
          "rules":{"pr_auc_ci_lower_above_zero":prci["lower"]>0,"positive_repeats_at_least_4_of_5":positive>=4,
          "brier_delta_within_tolerance":mean_bd<=BRIER_TOL,"log_loss_delta_within_tolerance":mean_ld<=LOGLOSS_TOL}},
          "calibration":{"metrics":cal_metrics,"intercept_slope":cal_slopes,"selected_method":calibration_method,
          "sigmoid_selected":bool(sigmoid_pass),"crossfit_folds":CAL_FOLDS},
          "bundle":{"file":bundle_path.name,"bytes":bundle_path.stat().st_size,"sha256":hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
          "feature_count":len(final_x.columns),"schema_match":True,"smoke_test_rows":len(sample),
          "status":bundle["status"]},
          "limitations":["Repeated CV and calibration are development-pool evidence, not independent external validation.",
          "The prior Phase 1 holdout is included only in the final refit after candidate selection; it is not a final untouched test.",
          "The deployable sigmoid calibrator is fitted on mean repeated OOF predictions; its application to the final refit model is an approximation requiring monitoring.",
          "No decision threshold, credit policy, or lending approval is defined."])
        report_path=root/"phase2f_finalisation_report.json"; report_path.write_text(json.dumps(report,indent=2))
        prefix=f"phase2/finalisation/runs/{run_id}"
        for path in (report_path,bundle_path):
            key=f"{prefix}/{path.name}"; s3.upload_file(str(path),bucket,key)
            if s3.head_object(Bucket=bucket,Key=key)["ContentLength"]!=path.stat().st_size: raise RuntimeError(f"R2 verify failed: {key}")
            print("PHASE2F_R2_OK",key,path.stat().st_size)
        for path,key in ((report_path,"phase2/finalisation/latest/phase2f_finalisation_report.json"),
                         (bundle_path,"phase2/finalisation/latest/home_credit_inference_bundle.joblib")):
            s3.upload_file(str(path),bucket,key)
            if s3.head_object(Bucket=bucket,Key=key)["ContentLength"]!=path.stat().st_size: raise RuntimeError(f"R2 latest verify failed: {key}")
        print("PHASE2F_SUCCESS",run_id)
        print("PHASE2F_DECISION",json.dumps(report["candidate_decision"],sort_keys=True))
        print("PHASE2F_CALIBRATION",json.dumps(report["calibration"],sort_keys=True))
        print("PHASE2F_BUNDLE",json.dumps(report["bundle"],sort_keys=True))
if __name__=="__main__": main()
