"""Streamlit-only Home Credit inference dashboard using the Phase 2F bundle."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Streamlit Cloud runs this file with dashboard/ as the script directory.
# Add the repository root so the dashboard package can be imported reliably.
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

st.set_page_config(page_title="Home Credit | Risk Intelligence",page_icon="📊",layout="wide")

ARTIFACT_DIR=ROOT/"artifacts"
BUNDLE_PATH=ARTIFACT_DIR/"home_credit_inference_bundle.joblib"
REPORT_PATH=ARTIFACT_DIR/"phase2f_finalisation_report.json"
DISCLAIMER=("Portfolio research demonstration only. Scores are not lending decisions, credit advice, "
            "eligibility determinations, or regulatory adverse-action reasons.")

# --- Analytics workbench: SQL EDA, cleaning evidence and model metrics ---
from dashboard.analytics import load_analytics, quality_summary
from dashboard.batch_scoring import build_batch_results

analytics = load_analytics()
eda_data = analytics["eda"]
quality_data = analytics["quality"]
phase2f_data = analytics["phase2f"]
st.title("Home Credit Risk Intelligence")
st.caption("Exploratory analytics • Data quality • Model validation • Local inference")
st.warning(DISCLAIMER)

eda_tab, cleaning_tab, metrics_tab = st.tabs([
    "SQL EDA Dashboard", "Python Data Cleaning & Quality", "Model Metrics & Graphs"
])

with eda_tab:
    st.subheader("SQL exploratory data analysis")
    if not eda_data:
        st.info("SQL EDA snapshot is not published yet. Run the SQL EDA workflow and then the analytics publishing workflow.")
    else:
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Training rows",f"{eda_data.get('training_rows',0):,}")
        c2.metric("Test rows",f"{eda_data.get('test_rows',0):,}")
        c3.metric("Numeric features",f"{eda_data.get('numeric_feature_count',0):,}")
        c4.metric("Default rate",f"{eda_data.get('default_rate',0):.2%}" if eda_data.get("default_rate") is not None else "N/A")
        counts=eda_data.get("target_counts",{})
        if counts:
            target_df=pd.DataFrame({"Outcome":["No payment difficulty","Payment difficulty"],
                "Applicants":[counts.get("0",0),counts.get("1",0)]})
            left,right=st.columns(2)
            with left:
                st.markdown("**Target distribution**")
                st.bar_chart(target_df.set_index("Outcome"))
            with right:
                st.markdown("**Class balance**")
                st.dataframe(target_df,use_container_width=True,hide_index=True)
        missing=analytics["missingness"]
        if not missing.empty:
            st.markdown("**Missingness by feature**")
            top=missing.sort_values("missing_pct",ascending=False).head(25).sort_values("missing_pct")
            st.bar_chart(top.set_index("column")[["missing_pct"]])
            st.dataframe(missing.sort_values("missing_pct",ascending=False).head(50),use_container_width=True,hide_index=True)
        associations=analytics["associations"]
        if not associations.empty and "standardized_mean_difference" in associations:
            st.markdown("**Univariate target-conditioned numeric differences**")
            top=associations.assign(abs_smd=associations.standardized_mean_difference.abs()).nlargest(25,"abs_smd").sort_values("standardized_mean_difference")
            st.bar_chart(top.set_index("feature")[["standardized_mean_difference"]],horizontal=True)
            st.caption("Standardized mean differences are descriptive screening diagnostics, not causal effects or standalone feature-selection rules.")
        for profile in eda_data.get("categorical_profiles",[]):
            with st.expander(f"Categorical profile: {profile.get('column')}"):
                levels=pd.DataFrame(profile.get("levels",[]))
                if not levels.empty:
                    st.bar_chart(levels.set_index("value")[["default_rate"]])
                    st.dataframe(levels,use_container_width=True,hide_index=True)
        with st.expander("SQL EDA methodology and limitations"):
            st.write(eda_data.get("methodology",[]))
            st.caption(f"Run: {eda_data.get('run_id','unknown')} · Engine: {eda_data.get('sql_engine','DuckDB')}")

with cleaning_tab:
    st.subheader("Python data cleaning and source-quality evidence")
    if not quality_data:
        st.info("Phase 1 quality-audit snapshot is not published yet. Run the Phase 1 Full Data Quality Audit workflow.")
    else:
        q=quality_summary(analytics)
        a,b,c,d=st.columns(4)
        a.metric("Source tables",q["tables"])
        b.metric("Source rows",f"{q['rows']:,}")
        c.metric("Exact duplicate rows",f"{q['exact_duplicate_rows']:,}")
        d.metric("SHA-256 checks",f"{q['integrity_passed']}/{q['integrity_total']}")
        st.markdown("**Table-level profile**")
        if not analytics["tables"].empty:
            st.dataframe(analytics["tables"],use_container_width=True,hide_index=True)
            st.bar_chart(analytics["tables"].set_index("file")[["rows"]])
        st.markdown("**Missingness and numeric distribution diagnostics**")
        cols=analytics["columns"]
        if not cols.empty:
            missing_cols=cols.dropna(subset=["null_pct"]).sort_values("null_pct",ascending=False).head(30)
            if not missing_cols.empty:
                st.bar_chart(missing_cols.set_index("column")[["null_pct"]],horizontal=True)
            dist_cols=cols.dropna(subset=["p01","median","p99"])
            if not dist_cols.empty:
                st.dataframe(dist_cols[["file","column","min","p01","median","p99","max","negative_count","zero_count"]].head(100),use_container_width=True,hide_index=True)
        for label,key in [
            ("Exact duplicates and key duplicates","duplicates"),
            ("Sentinel candidates","sentinels"),
            ("Domain-rule checks","domains"),
            ("Foreign-key orphan checks","foreign_keys"),
            ("Source integrity and train/test overlap","integrity"),
        ]:
            frame=analytics[key]
            with st.expander(label,expanded=(key=="sentinels")):
                if frame.empty: st.caption("No snapshot data available.")
                else: st.dataframe(frame,use_container_width=True,hide_index=True)
        st.markdown("**Approved cleaning principles**")
        st.write(quality_data.get("cleaning_policy",[]))
        st.markdown("**Interpretation limitations**")
        st.write(quality_data.get("limitations",[]))
        st.caption("This dashboard presents audit evidence. It does not silently modify or delete raw records. Cleaning transformations remain versioned and are governed by docs/PHASE1_DATA_CLEANING_POLICY.md.")

with metrics_tab:
    st.subheader("Model performance and calibration")
    if not phase2f_data:
        st.info("Phase 2F model report snapshot is not published yet.")
    else:
        decision=phase2f_data.get("candidate_decision",{})
        cal=phase2f_data.get("calibration",{})
        selected=decision.get("selected","not reported")
        st.write(f"**Selected candidate:** {selected} · **Calibration:** {cal.get('selected_method','not reported')}")
        repeats=pd.DataFrame(phase2f_data.get("repeat_metrics",[]))
        if not repeats.empty:
            metric=st.selectbox("Repeated-CV metric",["pr_auc","roc_auc","brier","log_loss"],key="phase2f_metric")
            st.markdown(f"**{metric.replace('_',' ').upper()} by repeat**")
            st.line_chart(repeats.pivot(index="repeat",columns="candidate",values=metric))
            st.dataframe(repeats,use_container_width=True,hide_index=True)
        deltas=pd.DataFrame(phase2f_data.get("paired_deltas",[]))
        if not deltas.empty:
            st.markdown("**Paired repeat-level deltas: ratio-enhanced minus reg_lambda=10**")
            delta_metric=st.selectbox("Paired delta",["pr_auc_delta","roc_auc_delta","brier_delta","log_loss_delta"],key="phase2f_delta")
            st.bar_chart(deltas.set_index("repeat")[[delta_metric]])
        ci=phase2f_data.get("pr_auc_delta_95pct_ci",{})
        if ci:
            x1,x2,x3=st.columns(3)
            x1.metric("Mean PR-AUC delta",f"{ci.get('mean',0):.6f}")
            x2.metric("95% CI lower",f"{ci.get('lower',0):.6f}")
            x3.metric("95% CI upper",f"{ci.get('upper',0):.6f}")
        calibration=cal.get("metrics",{})
        if calibration:
            cal_df=pd.DataFrame(calibration).T
            st.markdown("**Cross-fitted calibration comparison**")
            st.bar_chart(cal_df[["brier","log_loss"]])
            st.dataframe(cal_df,use_container_width=True)
        with st.expander("Candidate selection rules and limitations"):
            st.json(decision)
            st.write(phase2f_data.get("limitations",[]))

RATIO_FORMULAS={
 "CREDIT_TO_INCOME":("AMT_CREDIT","AMT_INCOME_TOTAL"),
 "ANNUITY_TO_INCOME":("AMT_ANNUITY","AMT_INCOME_TOTAL"),
 "CREDIT_TO_ANNUITY":("AMT_CREDIT","AMT_ANNUITY"),
 "GOODS_TO_CREDIT":("AMT_GOODS_PRICE","AMT_CREDIT"),
}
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
 st.caption(f"This bundle expects {len(feature_columns)} engineered features. Download the JSON template to get the exact field names and valid formatting.")
 json_template=json.dumps({name:None for name in feature_columns},indent=2)
 st.download_button("Download formatted JSON feature template",json_template,
                    "home_credit_applicant_template.json","application/json")
 raw_json=st.text_area("Applicant feature JSON",value="{}",height=220,
                       help="Paste one JSON object. Use double quotes around every field name and text value.")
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
 st.caption(f"Upload a feature-engineered applicant CSV. The model expects {len(feature_columns)} input features. Include SK_ID_CURR to identify each customer. Results show predicted probabilities, not predicted class labels.")
 csv_template=pd.DataFrame(columns=["SK_ID_CURR",*feature_columns]).to_csv(index=False)
 st.download_button(f"Download blank customer ID + {len(feature_columns)}-feature template",
                    csv_template,"home_credit_batch_template.csv","text/csv")
 sample_path=ROOT/"data"/"home_credit_batch_scoring_30.csv"
 if sample_path.exists():
  st.download_button("Download populated 30-applicant sample CSV",
                     sample_path.read_bytes(),"home_credit_batch_scoring_30.csv","text/csv",
                     help="A ready-to-score example with 30 applicants and the expected 461 columns.")
  st.caption("Use the populated sample to test the scorer. The blank template contains only column headers; add applicant rows before uploading it.")
 upload=st.file_uploader("Upload feature-engineered applicant CSV",type=["csv"],key="batch_upload")
 upload_digest=hashlib.sha256(upload.getvalue()).hexdigest() if upload is not None else None
 if upload is not None:
  try:
   upload_bytes=upload.getvalue()
   if not upload_bytes.strip():
    st.error("The uploaded CSV is 0 bytes. Choose a populated CSV or download the sample file above.")
   else:
    data=pd.read_csv(upload)
    st.write(f"{len(data):,} applicants × {len(data.columns):,} uploaded columns")
    if len(data)==0:
     st.error("This CSV has column headers but no applicant rows. It looks like the blank template. Add at least one applicant row beneath the header, or download the populated 30-applicant sample above.")
    elif len(data)>5000:
     st.error("For this free-tier demo, upload at most 5,000 rows.")
    elif st.button("Score uploaded applicants",type="primary",key="run_batch_scoring"):
     frame,missing=prepare_features(data,bundle)
     probabilities=predict_probabilities(bundle,frame)
     results=build_batch_results(data,probabilities)
     run_id=int(st.session_state.get("batch_run_id",0))+1
     st.session_state["batch_run_id"]=run_id
     st.session_state["batch_results"]=results
     st.session_state["batch_features"]=frame
     st.session_state["batch_missing_features"]=missing
     st.session_state["batch_selected_row"]=None
     st.session_state["batch_source_name"]=upload.name
     st.session_state["batch_upload_digest"]=upload_digest
  except pd.errors.EmptyDataError:
   st.error("The uploaded file has no CSV header or applicant rows. Download the populated sample above or upload a valid CSV.")
  except Exception as exc:
   st.error(f"Batch scoring failed: {exc}")

if upload is not None and st.session_state.get("batch_upload_digest")==upload_digest and "batch_results" in st.session_state:
 results=st.session_state["batch_results"]
 prepared=st.session_state["batch_features"]
 missing=st.session_state.get("batch_missing_features",[])
 run_id=int(st.session_state.get("batch_run_id",0))
 st.markdown("### Customer prediction results")
 if st.session_state.get("batch_source_name") and results["Customer ID"].astype(str).str.startswith("Row ").all():
  st.warning("This upload has no SK_ID_CURR column. Row labels are shown instead of real customer IDs.")
 st.caption("Predicted probability is the model's estimated probability of payment difficulties (TARGET=1). No 0/1 predicted class label is displayed.")
 st.caption("Confidence proxy = max(p, 1 − p). It is a distance-from-50% score, not a statistical confidence interval or a measure of model uncertainty.")
 st.caption("Absolute probability band: Low <20%, Medium 20%–<50%, High ≥50%. This is a display-only band, not a validated lending threshold.")
 st.caption("Relative probability groups rank applicants within this upload: lower third, middle third and upper third. They do not change the model probabilities and are not absolute risk ratings.")
 top1,top2,top3=st.columns(3)
 top1.metric("Applicants scored",f"{len(results):,}")
 top2.metric("Upper relative third",f"{int((results['Relative probability group']=='Upper third').sum()):,}")
 top3.metric("Mean predicted probability",f"{results['Predicted probability'].mean():.2%}")
 count_chart=results["Relative probability group"].value_counts().reindex(["Lower third","Middle third","Upper third"],fill_value=0)
 st.bar_chart(count_chart.rename("Applicants"))

 # Keep the downloadable CSV numeric so it can be reused for further analysis.
 export_results=results.drop(columns=["_row_index"]).copy()
 st.download_button("Download prediction results CSV",
                    export_results.to_csv(index=False),
                    "home_credit_batch_predictions.csv","text/csv",
                    key=f"download_batch_results_{run_id}")
 category_tabs=st.tabs(["Lower relative third","Middle relative third","Upper relative third"])
 selected_row=None
 for category,tab in zip(["Lower third","Middle third","Upper third"],category_tabs):
  with tab:
   subset=results.loc[results["Relative probability group"]==category].copy()
   st.write(f"{len(subset):,} customers")
   if subset.empty:
    st.info("No customers in this group.")
   else:
    table=subset.drop(columns=["_row_index"]).copy()
    table["Predicted probability"]=table["Predicted probability"].map(lambda v:f"{v:.2%}")
    table["Confidence proxy (%)"]=table["Confidence proxy (%)"].map(lambda v:f"{v:.1f}%")
    event=st.dataframe(table,use_container_width=True,hide_index=True,
                       on_select="rerun",selection_mode="single-row",
                       key=f"batch_results_{run_id}_{category.lower()}")
    if event.selection.rows:
     selected_row=int(subset.iloc[int(event.selection.rows[0])]["_row_index"])
 if selected_row is not None:
  st.session_state["batch_selected_row"]=selected_row
 selected_row=st.session_state.get("batch_selected_row")
 if selected_row is not None and 0<=int(selected_row)<len(results):
  i=int(selected_row)
  row=results.iloc[i]
  st.divider()
  st.subheader(f"Customer details: {row['Customer ID']}")
  m1,m2,m3=st.columns(3)
  m1.metric("Predicted probability",f"{row['Predicted probability']:.2%}")
  m2.metric("Confidence proxy",f"{row['Confidence proxy (%)']:.1f}%")
  m3.metric("Relative probability group",str(row["Relative probability group"]))
  st.markdown(f"**Full engineered feature vector ({prepared.shape[1]} features)**")
  st.caption("Values are the uploaded engineered inputs before the model pipeline's fitted imputation step. Missing values are shown as null; the model applies its trained preprocessing internally.")
  feature_details=pd.DataFrame({
      "Feature":prepared.columns.astype(str),
      "Value":prepared.iloc[i].to_numpy()
  })
  search=st.text_input("Search this customer's features",key=f"feature_search_{run_id}_{i}")
  if search.strip():
   feature_details=feature_details[feature_details["Feature"].str.contains(search.strip(),case=False,regex=False)]
  st.dataframe(feature_details,use_container_width=True,hide_index=True,height=520)
  full_details=pd.DataFrame({"Feature":prepared.columns.astype(str),"Value":prepared.iloc[i].to_numpy()})
  st.download_button("Download this customer's full feature profile",
                     full_details.to_csv(index=False),
                     f"customer_{row['Customer ID']}_features.csv","text/csv",
                     key=f"download_customer_features_{run_id}_{i}")
 if missing:
  st.warning(f"{len(missing)} expected model feature columns were missing and supplied as null. Predictions from incomplete feature uploads may be less informative.")
 st.info(DISCLAIMER)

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
