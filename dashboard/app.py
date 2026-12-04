"""Streamlit-only Home Credit inference dashboard using the Phase 2F bundle."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
ARTIFACT_DIR=ROOT/"artifacts"
BUNDLE_PATH=ARTIFACT_DIR/"home_credit_inference_bundle.joblib"
REPORT_PATH=ARTIFACT_DIR/"phase2f_finalisation_report.json"
DISCLAIMER=("Portfolio research demonstration only. Scores are not lending decisions, credit advice, "
            "eligibility determinations, or regulatory adverse-action reasons.")
RATIO_FORMULAS={
 "CREDIT_TO_INCOME":("AMT_CREDIT","AMT_INCOME_TOTAL"),
 "ANNUITY_TO_INCOME":("AMT_ANNUITY","AMT_INCOME_TOTAL"),
 "CREDIT_TO_ANNUITY":("AMT_CREDIT","AMT_ANNUITY"),
 "GOODS_TO_CREDIT":("AMT_GOODS_PRICE","AMT_CREDIT"),
}
st.set_page_config(page_title="Home Credit | Risk Intelligence",page_icon="📊",layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#0b1220 0%,#101a2b 55%,#111827 100%);color:#e5edf7;}
[data-testid="stMetric"] {background:#172338;border:1px solid #293b55;padding:16px;border-radius:14px;}
[data-testid="stSidebar"] {background:#111c2d;}
h1,h2,h3 {color:#f2f6fc;}
</style>
""",unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the audited model bundle…")
def load_bundle(bundle_path:str,report_path:str,bundle_mtime:float):
 del bundle_mtime
 bundle=joblib.load(bundle_path)
 if not isinstance(bundle,dict) or not {"model","feature_columns","candidate"}.issubset(bundle):
  raise ValueError("Inference bundle has an unexpected structure.")
 p=Path(report_path)
 return bundle,json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

def add_ratio_features(frame:pd.DataFrame,required_ratio_names:list[str])->pd.DataFrame:
 data=frame.copy()
 for name in required_ratio_names:
  if name not in RATIO_FORMULAS: raise ValueError(f"Unsupported engineered feature: {name}")
  numerator,denominator=RATIO_FORMULAS[name]
  if numerator in data and denominator in data:
   den=pd.to_numeric(data[denominator],errors="coerce").replace(0,np.nan)
   data[name]=pd.to_numeric(data[numerator],errors="coerce")/den
   data[name]=data[name].replace([np.inf,-np.inf],np.nan)
  elif name not in data: data[name]=np.nan
 return data

def prepare_features(frame:pd.DataFrame,bundle:dict):
 columns=[str(c) for c in bundle["feature_columns"]]
 data=frame.copy().drop(columns=["SK_ID_CURR","TARGET"],errors="ignore")
 data=add_ratio_features(data,[str(c) for c in bundle.get("ratio_features",[])])
 unexpected=sorted(set(data.columns)-set(columns))
 if unexpected: raise ValueError(f"Unexpected input columns: {unexpected[:20]}")
 missing=[c for c in columns if c not in data.columns]
 for c in missing: data[c]=np.nan
 data=data.reindex(columns=columns)
 for c in data.select_dtypes(include=["number"]).columns:
  data[c]=data[c].replace([np.inf,-np.inf],np.nan)
 return data,missing

def predict_probabilities(bundle:dict,frame:pd.DataFrame):
 raw=np.asarray(bundle["model"].predict_proba(frame))[:,1]
 if bundle.get("calibration_method")=="sigmoid":
  calibrator=bundle.get("calibrator")
  if calibrator is None: raise ValueError("Sigmoid calibration declared but calibrator is missing.")
  clipped=np.clip(raw,1e-6,1-1e-6)
  logits=np.log(clipped/(1-clipped)).reshape(-1,1)
  return np.asarray(calibrator.predict_proba(logits))[:,1]
 return raw

st.title("Home Credit Risk Intelligence")
st.caption("Home Credit Default Risk • Local Python inference • Streamlit Community Cloud")
st.warning(DISCLAIMER)
if not BUNDLE_PATH.exists():
 st.info("**Audited model bundle not published yet.** Run the bundle publishing workflow after reviewing the Phase 2F report.")
 st.stop()
try:
 bundle,report=load_bundle(str(BUNDLE_PATH),str(REPORT_PATH),BUNDLE_PATH.stat().st_mtime)
 feature_columns=[str(c) for c in bundle["feature_columns"]]
 if not feature_columns or len(feature_columns)!=len(set(feature_columns)): raise ValueError("Invalid feature schema.")
 if len(feature_columns)!=int(bundle.get("feature_count",len(feature_columns))): raise ValueError("Feature count does not match schema.")
except Exception as exc:
 st.error(f"Model bundle could not be loaded: {type(exc).__name__}: {exc}")
 st.stop()
model_name=f"LightGBM ({bundle.get('candidate','candidate')})"
model_version=bundle.get("model_version","unversioned")
calibration_method=bundle.get("calibration_method","raw")
st.sidebar.header("Model bundle")
st.sidebar.write(f"**Model:** {model_name}")
st.sidebar.write(f"**Version:** {model_version}")
st.sidebar.write(f"**Features:** {len(feature_columns):,}")
st.sidebar.write(f"**Calibration:** {calibration_method}")
st.sidebar.caption("Loaded from this repository and cached in the Streamlit process.")
single_tab,batch_tab,evidence_tab=st.tabs(["Single customer","Batch scoring","Model evidence"])
with single_tab:
 st.subheader("Score one applicant")
 st.caption("Paste applicant-level source features as JSON. Required application ratios are calculated automatically.")
 raw_json=st.text_area("Applicant feature JSON",value="{}",height=220)
 if st.button("Estimate risk score",type="primary"):
  try:
   payload=json.loads(raw_json)
   if not isinstance(payload,dict): raise ValueError("Input must be a single JSON object.")
   frame,missing=prepare_features(pd.DataFrame([payload]),bundle)
   probability=float(predict_probabilities(bundle,frame)[0])
   st.metric("Estimated probability of payment difficulties",f"{probability:.2%}")
   if missing: st.warning(f"{len(missing)} model columns were omitted and supplied as null. Provide source features for meaningful scoring.")
   st.caption(f"Model version: {model_version} · Calibration: {calibration_method}")
   st.info(DISCLAIMER)
  except Exception as exc: st.error(f"Could not score this applicant: {exc}")
with batch_tab:
 st.subheader("Batch scoring")
 upload=st.file_uploader("Upload CSV with applicant-level source features",type=["csv"])
 if upload is not None:
  try:
   data=pd.read_csv(upload)
   st.write(f"{len(data):,} applicants × {len(data.columns):,} uploaded columns")
   if len(data)==0: st.error("The uploaded file is empty.")
   elif len(data)>5000: st.error("For this free-tier demo, upload at most 5,000 rows.")
   elif st.button("Score uploaded applicants"):
    frame,missing=prepare_features(data,bundle)
    scored=data.copy()
    scored["estimated_probability"]=predict_probabilities(bundle,frame)
    st.dataframe(scored.head(1000),use_container_width=True)
    st.download_button("Download scored CSV",scored.to_csv(index=False),"home_credit_risk_scores.csv","text/csv")
    if missing: st.warning(f"{len(missing)} model columns were absent and supplied as null.")
    st.info(DISCLAIMER)
  except Exception as exc: st.error(f"Batch scoring failed: {exc}")
with evidence_tab:
 st.subheader("Model validation evidence")
 st.write({"model_name":model_name,"model_version":model_version,"candidate":bundle.get("candidate"),
  "feature_count":len(feature_columns),"ratio_features":bundle.get("ratio_features",[]),
  "calibration_method":calibration_method,"decision_threshold":bundle.get("threshold"),
  "status":bundle.get("status"),"training_rows":bundle.get("training_rows"),
  "training_source_sha256":bundle.get("training_source_sha256")})
 if report: st.json(report)
 else: st.info("Phase 2F validation report is not bundled.")
 st.caption("No lending threshold is defined. This is a portfolio research demonstration, not an underwriting tool.")
