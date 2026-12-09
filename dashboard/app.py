"""Streamlit-only Home Credit inference dashboard using the audited Phase 6 bundle."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import sys
from datetime import datetime, timezone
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
REPORT_PATH=ARTIFACT_DIR/"phase6_clean_application_benchmark_report.json"
PHASE6_REPORT_PATH=REPORT_PATH
DISCLAIMER=("Application-table-only portfolio research demonstration. Application-field timing has not been independently "
            "audited, and there is no independent temporal or external validation. Scores are not lending decisions, credit "
            "advice, eligibility determinations, or regulatory adverse-action reasons.")
APP_BUILD_ID="analyst-reliability-workbench-2026-12-09-v1"

def _humanize_evidence_key(value):
    """Turn machine-oriented evidence keys into readable dashboard labels."""
    label = str(value).replace("_", " ").replace("-", " ").strip()
    return label[:1].upper() + label[1:] if label else "Evidence"


def _format_evidence_value(value):
    if value is None:
        return "Not reported"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.6g}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def render_structured_evidence(value, raw_label="Technical details (raw evidence)"):
    """Render audit/model evidence for people while retaining the exact source JSON."""
    def render_node(node, depth=0):
        if isinstance(node, dict):
            scalar_items = [(key, item) for key, item in node.items()
                            if not isinstance(item, (dict, list))]
            nested_items = [(key, item) for key, item in node.items()
                            if isinstance(item, (dict, list))]
            if scalar_items:
                table = pd.DataFrame({
                    "Field": [_humanize_evidence_key(key) for key, _ in scalar_items],
                    "Value": [_format_evidence_value(item) for _, item in scalar_items],
                })
                st.dataframe(table, use_container_width=True, hide_index=True)
            for key, item in nested_items:
                with st.expander(_humanize_evidence_key(key)):
                    render_node(item, depth + 1)
        elif isinstance(node, list):
            if not node:
                st.caption("No items reported.")
            elif all(isinstance(item, dict) for item in node):
                table = pd.DataFrame(node)
                table.columns = [_humanize_evidence_key(column) for column in table.columns]
                st.dataframe(table, use_container_width=True, hide_index=True)
            elif all(not isinstance(item, (dict, list)) for item in node):
                for item in node:
                    st.markdown(f"- {_format_evidence_value(item)}")
            else:
                for index, item in enumerate(node, start=1):
                    with st.expander(f"Evidence item {index}"):
                        render_node(item, depth + 1)
        else:
            st.write(_format_evidence_value(node))

    render_node(value)
    with st.expander(raw_label):
        st.json(value)



# --- Analytics workbench: SQL EDA, cleaning evidence and model metrics ---
from dashboard.analytics import load_analytics, quality_summary
from dashboard.batch_scoring import build_batch_results, export_batch_results
from dashboard.reliability import calibration_by_fold, calibration_diagnostics, fairness_diagnostics, drift_report, feature_timing_gate, fit_ood_detector, score_ood, shap_contributions
from dashboard.inference import (
    find_identifier_derived_features,
    prepare_features,
    predict_probabilities,
)

analytics = load_analytics()
eda_data = analytics["eda"]
quality_data = analytics["quality"]
phase2f_data = analytics["phase2f"]
st.title("Home Credit Risk Intelligence")
st.caption("Credit-risk research • Applicant scoring • Model evidence • Governance")
st.warning(DISCLAIMER)

project_tab, eda_tab, cleaning_tab, metrics_tab = st.tabs([
    "Project & Governance", "SQL EDA Dashboard", "Python Data Cleaning & Quality", "Model Metrics & Graphs"
])

with project_tab:
    st.subheader("Portfolio project overview")
    st.markdown(
        "An end-to-end credit-risk research workbench covering source-data audits, "
        "application-only modelling, probability scoring, reliability diagnostics and release governance."
    )
    audit_path = ROOT / "docs" / "feature_availability_audit.csv"
    if audit_path.exists():
        try:
            overview_audit = pd.read_csv(audit_path)
            active_features = len(overview_audit)
            not_verified = int((overview_audit.get("available_at_decision", pd.Series(dtype=str)).astype(str) == "NOT_VERIFIED").sum())
        except Exception:
            active_features, not_verified = 125, 125
    else:
        active_features, not_verified = 125, 125
    overview_left, overview_mid, overview_right = st.columns(3)
    overview_left.metric("Active Phase 6 features", f"{active_features:,}")
    overview_mid.metric("Point-in-time not verified", f"{not_verified:,}")
    overview_right.metric("Compatible external cohorts", "0 accepted")

    st.markdown("#### Two separate model tracks")
    phase4_col, phase6_col = st.columns(2)
    with phase4_col:
        st.markdown("**Phase 4 — frozen historical baseline**")
        st.success("FROZEN · DEVELOPMENT RESEARCH ONLY")
        st.write("Historical full-feature pipeline with a nine-member LightGBM scorer. Its scorer, calibration and diagnostic threshold are frozen.")
        st.write("Repeated nested development ranges:")
        st.metric("ROC-AUC", "0.78223–0.78351")
        st.metric("PR-AUC", "0.27664–0.27820")
        st.caption("These metrics belong only to Phase 4. They are not Phase 6 results, temporal validation or external validation.")
        st.markdown("[Read the Phase 4 freeze record](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/docs/PHASE4_FROZEN_BASELINE.md)")
    with phase6_col:
        st.markdown("**Phase 6 — active application-only dashboard scorer**")
        st.warning("RESEARCH ONLY · FEATURE TIMING NOT VERIFIED")
        st.write("Separate application-only 125-feature inference bundle. Historical aggregates are excluded from this active scorer.")
        st.metric("Feature availability status", f"{not_verified}/{active_features} NOT_VERIFIED")
        st.write("No lending threshold is defined. No independent external cohort has been accepted.")
        st.markdown("[Read the model release gate](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/docs/MODEL_RELEASE_GATE.md)")

    st.markdown("#### What this application demonstrates")
    st.markdown(
        "- Single-applicant and batch probability scoring with downloadable results.\n"
        "- Model schema, calibration metadata and feature-level inspection.\n"
        "- Optional local TreeSHAP attribution where the bundled model supports it.\n"
        "- SQL EDA, data-quality evidence, calibration and subgroup diagnostics.\n"
        "- Population drift and out-of-distribution screening with uploaded reference data."
    )
    st.info("A predicted probability is not a decision, guarantee, confidence interval or approval recommendation. This public-data project is for portfolio demonstration and educational analysis only.")
    st.markdown("#### Evidence and limitations")
    st.markdown(
        "- [125-feature evidence register](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/docs/feature_availability_audit.csv) — all active features remain NOT_VERIFIED.\n"
        "- [Feature evidence desk review](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/docs/PHASE7_FEATURE_EVIDENCE_REVIEW.md) — AI-assisted desk review; human source-owner sign-off is pending.\n"
        "- [Portfolio readiness and responsible-use note](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/docs/PORTFOLIO_READINESS.md)."
    )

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
            render_structured_evidence(eda_data.get("methodology", []))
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
        render_structured_evidence(quality_data.get("cleaning_policy", []))
        st.markdown("**Interpretation limitations**")
        render_structured_evidence(quality_data.get("limitations", []))
        st.caption("This dashboard presents audit evidence. It does not silently modify or delete raw records. Cleaning transformations remain versioned and are governed by docs/PHASE1_DATA_CLEANING_POLICY.md.")

with metrics_tab:
    st.subheader("Clean application-only model benchmark")
    if not PHASE6_REPORT_PATH.exists():
        st.info("The corrected application-only LightGBM/CatBoost benchmark has not been published yet. Run the corrected feature-engineering workflow followed by Phase 6.")
    else:
        try:
            phase6_report=json.loads(PHASE6_REPORT_PATH.read_text(encoding="utf-8"))
            candidate_rows=[]
            for candidate, evidence in phase6_report.get("candidates",{}).items():
                raw=evidence.get("metrics",{}).get("raw",{})
                calibrated=evidence.get("metrics",{}).get("sigmoid_crossfit",{})
                candidate_rows.append({
                    "Candidate":candidate,
                    "Model":evidence.get("model_type","unknown"),
                    "Features":evidence.get("feature_count",0),
                    "Quality filter":evidence.get("feature_filter","baseline"),
                    "Scorer eligible":bool(evidence.get("promotion_eligible",False)),
                    "PR-AUC":raw.get("pr_auc",{}).get("mean"),
                    "ROC-AUC":raw.get("roc_auc",{}).get("mean"),
                    "Brier":raw.get("brier",{}).get("mean"),
                    "Log loss":raw.get("log_loss",{}).get("mean"),
                    "Calibrated Brier":calibrated.get("brier",{}).get("mean"),
                    "Calibrated log loss":calibrated.get("log_loss",{}).get("mean"),
                })
            if candidate_rows:
                comparison=pd.DataFrame(candidate_rows).sort_values("PR-AUC",ascending=False)
                st.write(f"**Development-best candidate:** {phase6_report.get('development_best_candidate_for_review_only','not reported')}")
                st.dataframe(comparison,use_container_width=True,hide_index=True)
                st.caption("Matched repeated stratified OOF on the development pool. These values compare candidates; they are not external or temporal validation.")
            st.warning("Active scorer uses application-table fields only. Application-time availability has not been independently audited; no lending threshold is defined.")
        except Exception as exc:
            st.error(f"Phase 6 benchmark report could not be read: {type(exc).__name__}: {exc}")

    with st.expander("Historical Phase 2F full-feature development evidence"):
        if not phase2f_data:
            st.info("Historical Phase 2F snapshot is not published.")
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
                st.markdown("**Candidate selection rules**")
                render_structured_evidence(decision)
                st.markdown("**Interpretation limitations**")
                render_structured_evidence(phase2f_data.get("limitations", []))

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

if not BUNDLE_PATH.exists():
 st.info("**Audited application-only model bundle not published yet.** Complete the Phase 6 benchmark and run the audited bundle publishing workflow.")
 st.stop()
try:
 bundle,report=load_bundle(str(BUNDLE_PATH),str(REPORT_PATH),BUNDLE_PATH.stat().st_mtime)
 feature_columns=[str(c) for c in bundle["feature_columns"]]
 if not feature_columns or len(feature_columns)!=len(set(feature_columns)): raise ValueError("Invalid feature schema.")
 if len(feature_columns)!=int(bundle.get("feature_count",len(feature_columns))): raise ValueError("Feature count does not match schema.")
 contaminated=find_identifier_derived_features(feature_columns)
 if contaminated:
  raise ValueError(f"Scoring disabled: bundle includes identifier-derived features: {contaminated[:12]}")
 if bundle.get("feature_scope")!="application_only" or bundle.get("uses_historical_aggregates") is not False:
  raise ValueError("Scoring disabled: only the clean application-only portfolio bundle is accepted.")
 if "DAYS_EMPLOYED_ANOMALY" not in feature_columns:
  raise ValueError("Scoring disabled: bundle is missing the employment sentinel indicator.")
 sentinel_evidence=report.get("feature_integrity",{}).get("employment_sentinel",{})
 if sentinel_evidence.get("value")!=365243 or sentinel_evidence.get("derived_flag")!="DAYS_EMPLOYED_ANOMALY":
  raise ValueError("Scoring disabled: model report does not prove the approved employment sentinel treatment.")
 quality_filters=report.get("protocol",{}).get("feature_quality_filters",{})
 if not {"baseline","missing_99_5","low_info_98"}.issubset(quality_filters):
  raise ValueError("Scoring disabled: model report lacks fold-local feature-quality evidence.")
 if not {
  "lgbm_application_missing_99_5_sensitivity",
  "lgbm_application_low_info_98_sensitivity",
 }.issubset(report.get("candidates",{})):
  raise ValueError("Scoring disabled: benchmark report lacks feature-quality sensitivity candidates.")
 eligible_candidates=set(report.get("promotion_eligible_candidates",[]))
 if bundle.get("candidate") not in eligible_candidates:
  raise ValueError("Scoring disabled: active candidate is not in the predeclared promotion-eligible model set.")
 if report.get("bundle",{}).get("candidate")!=bundle.get("candidate"):
  raise ValueError("Scoring disabled: bundle candidate does not match its Phase 6 evidence report.")
except Exception as exc:
 st.error(f"Model bundle could not be loaded: {type(exc).__name__}: {exc}")
 st.stop()
model_name=f"{str(bundle.get('model_type','lightgbm')).upper()} ({bundle.get('candidate','candidate')})"
model_version=bundle.get("model_version","unversioned")
calibration_method=bundle.get("calibration_method","raw")
st.sidebar.header("Model bundle")
st.sidebar.write(f"**Model:** {model_name}")
st.sidebar.write(f"**Version:** {model_version}")
st.sidebar.write(f"**Features:** {len(feature_columns):,}")
st.sidebar.write(f"**Calibration:** {calibration_method}")
st.sidebar.write(f"**Feature scope:** {bundle.get('feature_scope','unknown')}")
st.sidebar.caption("Loaded from the verified application-only bundle and cached in the Streamlit process.")
st.sidebar.caption(f"Dashboard build: {APP_BUILD_ID}")
feature_audit_path=ROOT/"docs"/"feature_availability_audit.csv"
point_in_time_verified=False
if feature_audit_path.exists():
    feature_audit_runtime=pd.read_csv(feature_audit_path)
    point_in_time_verified=feature_timing_gate(feature_audit_runtime,feature_columns)
if not point_in_time_verified:
    st.sidebar.warning("Point-in-time feature availability is NOT VERIFIED. Scoring is research-only.")
research_ack=st.sidebar.checkbox("I understand feature timing is unverified and will use scores for research only.",value=False)
single_tab,batch_tab,evidence_tab,analyst_tab=st.tabs(["Single customer","Batch scoring","Model evidence","Analyst reliability"])
with single_tab:
 st.subheader("Score one applicant")
 st.caption(f"This bundle expects {len(feature_columns)} engineered features. Download the JSON template to get the exact field names and valid formatting.")
 json_template=json.dumps({name:None for name in feature_columns},indent=2)
 st.download_button("Download formatted JSON feature template",json_template,
                    "home_credit_applicant_template.json","application/json")
 raw_json=st.text_area("Applicant feature JSON",value="{}",height=220,
                       help="Paste one JSON object. Use double quotes around every field name and text value.")
 if st.button("Estimate risk score",type="primary",disabled=(not point_in_time_verified and not research_ack)):
  try:
   payload=json.loads(raw_json)
   if not isinstance(payload,dict): raise ValueError("Input must be a single JSON object.")
   frame,missing=prepare_features(
    pd.DataFrame([payload]),bundle,allow_missing_columns=True
   )
   probability=float(predict_probabilities(bundle,frame)[0])
   score_time=datetime.now(timezone.utc).isoformat(timespec="seconds")
   st.session_state["last_single_frame"]=frame.copy()
   st.session_state["last_single_probability"]=probability
   st.session_state["last_single_scored_at"]=score_time
   st.metric("Estimated probability of payment difficulties",f"{probability:.2%}")
   if missing:
    st.warning(f"{len(missing)} model columns were omitted and supplied as null: {missing[:12]}. This score has incomplete feature coverage.")
   missing_share=float(frame.isna().mean(axis=1).iloc[0])
   if missing_share>0.50:
    st.warning(f"{missing_share:.1%} of this applicant's model inputs are null. Treat this estimate cautiously and provide the complete engineered feature profile.")
   st.caption(f"Model version: {model_version} · Calibration: {calibration_method} · Scored at {score_time} UTC")
   st.info(DISCLAIMER)
  except Exception as exc: st.error(f"Could not score this applicant: {exc}")
with batch_tab:
 st.subheader("Batch scoring")
 st.caption(f"Upload a feature-engineered applicant CSV with the exact {len(feature_columns)}-feature model schema. Include SK_ID_CURR to identify each customer. The app never displays a predicted 0/1 class label.")
 csv_template=pd.DataFrame(columns=["SK_ID_CURR",*feature_columns]).to_csv(index=False)
 st.download_button(f"Download blank customer ID + {len(feature_columns)}-feature template",
                    csv_template,"home_credit_batch_template.csv","text/csv")
 sample_path=ROOT/"data"/"home_credit_batch_scoring_30.csv"
 if sample_path.exists():
  try:
   sample_header=pd.read_csv(sample_path,nrows=0).columns.astype(str).tolist()
   expected_sample_header=["SK_ID_CURR",*feature_columns]
   if sample_header==expected_sample_header:
    st.download_button("Download populated 30-applicant sample CSV",
                       sample_path.read_bytes(),"home_credit_batch_scoring_30.csv","text/csv",
                       help="A ready-to-score example verified against the active model feature schema.")
    st.caption("The populated sample schema matches the active bundle. The blank template contains headers only.")
   else:
    st.info("The sample CSV is being regenerated for the active model schema. Use the blank template only after adding applicant rows.")
  except Exception as exc:
   st.warning(f"The sample CSV could not be validated against this model: {type(exc).__name__}: {exc}")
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
     st.error("This CSV has column headers but no applicant rows. Add applicant rows before scoring.")
    elif len(data)>5000:
     st.error("For this free-tier demo, upload at most 5,000 rows.")
    elif st.button("Score uploaded applicants",type="primary",key="run_batch_scoring",disabled=(not point_in_time_verified and not research_ack)):
     frame,_=prepare_features(data,bundle)
     probabilities=predict_probabilities(bundle,frame)
     results=build_batch_results(data,probabilities)
     batch_scored_at=datetime.now(timezone.utc).isoformat(timespec="seconds")
     results["Model version"]=str(model_version)
     results["Scored at UTC"]=batch_scored_at
     run_id=int(st.session_state.get("batch_run_id",0))+1
     st.session_state["batch_scored_at"]=batch_scored_at
     history=list(st.session_state.get("batch_history",[]))
     history.append({"scored_at_utc":batch_scored_at,"model_version":str(model_version),"applicants":int(len(results)),"mean_probability":float(results["Predicted probability"].mean()),"median_probability":float(results["Predicted probability"].median()),"p90_probability":float(results["Predicted probability"].quantile(0.90)),"missing_input_share":float(frame.isna().to_numpy().mean())})
     st.session_state["batch_history"]=history[-20:]
     st.session_state["batch_run_id"]=run_id
     st.session_state["batch_results"]=results
     st.session_state["batch_features"]=frame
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
 run_id=int(st.session_state.get("batch_run_id",0))
 st.markdown("### Complete customer prediction results")
 if results["Customer ID"].astype(str).str.startswith("Row ").all():
  st.warning("This upload has no SK_ID_CURR column. Row numbers are shown instead of customer identifiers.")

 st.caption("Predicted probability estimates the model's probability of payment difficulties (TARGET=1). It is not a guarantee, an approval decision, or a model-confidence estimate.")
 st.caption("No confidence interval or applicant-level uncertainty estimate is produced by this model. The previous max(p, 1-p) display was removed because it was not statistical confidence.")
 st.caption("Absolute probability bands (Low <20%, Medium 20%–<50%, High ≥50%) are display-only groupings, not validated lending thresholds. Relative thirds rank only the applicants in this upload.")
 if eda_data.get("default_rate") is not None:
  st.caption(f"Historical training-set payment-difficulty prevalence: {eda_data['default_rate']:.2%} across {int(eda_data.get('training_rows',0)):,} labelled applicants. This is context only; the uploaded batch has no observed outcomes.")

 band_order=["Low","Medium","High"]
 band_counts=results["Absolute probability band"].value_counts().reindex(band_order,fill_value=0)
 relative_order=["Lower third","Middle third","Upper third"]
 relative_counts=results["Relative probability group"].value_counts().reindex(relative_order,fill_value=0)
 max_probability=float(results["Predicted probability"].max())
 c1,c2,c3=st.columns(3)
 c1.metric("Applicants scored",f"{len(results):,}")
 c2.metric("Highest predicted probability",f"{max_probability:.2%}")
 c3.metric("Applicants at or above 20%",f"{int((results['Predicted probability']>=0.20).sum()):,}")
 left,right=st.columns(2)
 with left:
  st.markdown("**Absolute probability bands**")
  st.bar_chart(band_counts.rename("Applicants"))
 with right:
  st.markdown("**Relative batch ranking**")
  st.bar_chart(relative_counts.rename("Applicants"))
 if max_probability<0.20:
  st.info(f"No applicant in this upload reached the 20% display band. The highest model probability is {max_probability:.2%}; this does not mean the batch has zero risk.")
 row_missing_share=prepared.isna().mean(axis=1)
 high_missing_rows=np.flatnonzero(row_missing_share.to_numpy()>0.70)
 if len(high_missing_rows):
  affected_ids=results.iloc[high_missing_rows]["Customer ID"].astype(str).tolist()
  st.warning(f"{len(high_missing_rows)} applicants have more than 70% null model inputs. Review feature coverage for: {affected_ids[:10]}")

 # One table always contains the entire batch. This removes group-tab CSV exports
 # that previously made a partial group look like the complete prediction file.
 export_results=export_batch_results(results, expected_rows=len(prepared))
 if len(export_results) != len(prepared) or len(export_results) != len(results):
  st.error("Export integrity check failed: CSV row count does not match the applicants scored. Do not use this export.")
  st.stop()
 st.caption(f"Export integrity verified: {len(export_results):,} CSV rows for {len(prepared):,} applicants scored.")
 st.download_button(
  f"Download ALL {len(export_results):,} scored applicants (CSV)",
  export_results.to_csv(index=False,float_format="%.10g"),
  "home_credit_batch_predictions.csv",
  "text/csv",
  key=f"download_batch_results_{run_id}",
  help="Exports every applicant in this upload, sorted from highest to lowest predicted probability."
 )
 st.caption("The table below shows every scored applicant, sorted from highest to lowest probability. Its table export also contains the complete batch.")
 display_results=results.sort_values(
  "Predicted probability",ascending=False,kind="mergesort"
 ).reset_index(drop=True)
 display_table=display_results.drop(columns=["_row_index"]).copy()
 event=st.dataframe(
  display_table,
  use_container_width=True,
  hide_index=True,
  height=520,
  on_select="rerun",
  selection_mode="single-row",
  key=f"all_batch_results_{run_id}",
  column_config={
   "Predicted probability":st.column_config.NumberColumn(
    "Predicted probability",format="percent"
   )
  },
 )
 if event.selection.rows:
  selected_row=int(display_results.iloc[int(event.selection.rows[0])]["_row_index"])
  st.session_state["batch_selected_row"]=selected_row

 selected_row=st.session_state.get("batch_selected_row")
 if selected_row is not None and 0<=int(selected_row)<len(results):
  i=int(selected_row)
  row=results.iloc[i]
  st.divider()
  st.subheader(f"Customer details: {row['Customer ID']}")
  m1,m2,m3=st.columns(3)
  m1.metric("Predicted probability",f"{row['Predicted probability']:.2%}")
  m2.metric("Absolute probability band",str(row["Absolute probability band"]))
  m3.metric("Relative probability group",str(row["Relative probability group"]))
  st.markdown(f"**Full engineered feature vector ({prepared.shape[1]} features)**")
  st.caption("Values are the uploaded engineered inputs before the model pipeline's fitted imputation step. Missing values inside valid feature columns are shown as null; the model applies its trained preprocessing internally.")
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
                     key=f"download_customer_features_{run_id}")
 st.info(DISCLAIMER)

if st.session_state.get("batch_history"):
 st.subheader("Recent batch scoring comparison (current session only)")
 history_frame=pd.DataFrame(st.session_state["batch_history"])
 st.dataframe(history_frame,use_container_width=True,hide_index=True)
 st.caption("Session-scoped aggregate history only: no applicant identifiers or feature rows are stored, and the history resets when the Streamlit session ends.")

with evidence_tab:
 st.subheader("Model validation evidence")
 metadata_evidence = {
  "model_name":model_name,"model_version":model_version,"candidate":bundle.get("candidate"),
  "model_type":bundle.get("model_type"),"feature_scope":bundle.get("feature_scope"),
  "uses_historical_aggregates":bundle.get("uses_historical_aggregates"),
  "feature_count":len(feature_columns),"ratio_features":bundle.get("ratio_features",[]),
  "categorical_features":bundle.get("categorical_columns",[]),
  "calibration_method":calibration_method,"decision_threshold":bundle.get("threshold"),
  "status":bundle.get("status"),"training_rows":bundle.get("training_rows"),
  "training_source_sha256":bundle.get("training_source_sha256"),
  "point_in_time_status":bundle.get("point_in_time_status"),
  "external_evaluation_eligible":False}
 render_structured_evidence(metadata_evidence, "Technical details (raw model metadata)")
 if report:
  st.markdown("#### Benchmark and validation report")
  render_structured_evidence(report, "Technical details (raw validation report)")
 else: st.info("Phase 6 benchmark evidence is not bundled; scoring should be reviewed against the published release report.")
 st.caption("No lending threshold is defined. This is a portfolio research demonstration, not an underwriting tool.")


with analyst_tab:
 st.subheader("Analyst reliability workbench")
 audit_path=ROOT/"docs"/"feature_availability_audit.csv"
 if audit_path.exists():
  feature_audit=pd.read_csv(audit_path)
  st.markdown("#### Point-in-time feature provenance")
  st.metric("Active features not yet verified",int((feature_audit["available_at_decision"]=="NOT_VERIFIED").sum()))
  st.dataframe(feature_audit,use_container_width=True,hide_index=True,height=260)
  st.caption("No feature is treated as safe until source-system timing evidence is reviewed and recorded.")
 st.warning("Diagnostics require the correct reference population and, for calibration/fairness, observed matured outcomes. Unlabelled batch scores cannot establish accuracy, fairness, or calibration.")
 st.markdown("#### Applicant-level explanation")
 last_frame=st.session_state.get("last_single_frame")
 if last_frame is None:
  st.info("Score a single applicant first. The app retains only that feature row in the current Streamlit session.")
 else:
  st.caption(f"Last single score: {st.session_state.get('last_single_probability',float('nan')):.2%} · {st.session_state.get('last_single_scored_at','unknown')} UTC")
  if st.button("Generate local TreeSHAP explanation",key="generate_local_shap"):
   try:
    contributions=shap_contributions(bundle["model"],last_frame)
    st.dataframe(contributions.head(20),use_container_width=True,hide_index=True)
    st.caption("SHAP values are model-attribution values, not causal effects, reasons approved by a lender, or confidence intervals. Direction is relative to the explainer's expected value.")
   except Exception as exc:
    st.warning(f"Local TreeSHAP is unavailable for this bundle/model wrapper: {exc}")

 st.divider()
 st.markdown("#### Calibration and subgroup fairness")
 labelled_file=st.file_uploader("Upload an independent labelled evaluation CSV",type=["csv"],key="reliability_labelled")
 if labelled_file is not None:
  try:
   labelled=pd.read_csv(labelled_file)
   if len(labelled)>500000:
    st.error("Limit this interactive audit to 500,000 rows.")
   elif len(labelled)<2:
    st.error("The evaluation file has too few rows.")
   else:
    columns=labelled.columns.astype(str).tolist()
    default_y=columns.index("TARGET") if "TARGET" in columns else 0
    default_p=columns.index("Predicted probability") if "Predicted probability" in columns else (1 if len(columns)>1 else 0)
    y_col=st.selectbox("Observed outcome column",columns,index=default_y,key="rel_y")
    p_col=st.selectbox("Predicted probability column",columns,index=default_p,key="rel_p")
    if y_col==p_col:
     st.error("Choose different outcome and probability columns.")
    else:
     if st.button("Run calibration diagnostics",key="run_calibration_audit"):
      try:
       cal=calibration_diagnostics(labelled[y_col],labelled[p_col])
       calibration_summary={k:v for k,v in cal.items() if k!="risk_deciles"}
       render_structured_evidence(calibration_summary, "Technical details (raw calibration summary)")
       st.markdown("**Observed vs predicted rate by equal-frequency risk decile**")
       st.line_chart(cal["risk_deciles"].set_index("risk_decile")[["mean_predicted","observed_rate"]])
       st.dataframe(cal["risk_deciles"],use_container_width=True,hide_index=True)
      except Exception as exc: st.error(f"Calibration audit failed: {exc}")
     fold_candidates=[x for x in columns if x not in {y_col,p_col}]
     if fold_candidates:
      fold_col=st.selectbox("Optional validation-fold identifier",fold_candidates,key="rel_fold")
      if st.button("Check calibration stability by fold",key="run_fold_calibration"):
       try:
        fold_report=calibration_by_fold(labelled[y_col],labelled[p_col],labelled[fold_col])
        st.dataframe(fold_report,use_container_width=True,hide_index=True)
        st.caption("Fold-wise diagnostics are comparable only when fold assignment was predeclared and predictions are genuinely out-of-fold.")
       except Exception as exc: st.error(f"Fold calibration audit failed: {exc}")
     group_candidates=[x for x in columns if x not in {y_col,p_col}]
     if group_candidates:
      group_col=st.selectbox("Protected / proxy group field for descriptive fairness review",group_candidates,key="rel_group")
      intersection_candidates=[x for x in group_candidates if x!=group_col]
      intersection_col=st.selectbox("Optional second field for intersectional analysis",["None",*intersection_candidates],key="rel_intersection")
      threshold=st.slider("Analysis-only threshold (not a lending policy)",0.01,0.99,0.50,0.01,key="fairness_threshold")
      min_group=st.number_input("Minimum subgroup size",min_value=10,max_value=1000,value=30,step=10,key="fairness_min_group")
      if st.button("Run subgroup fairness diagnostics",key="run_fairness_audit"):
       try:
        group_values=labelled[group_col].astype("string").fillna("__MISSING__")
        if intersection_col!="None":
         group_values=group_values+" × "+labelled[intersection_col].astype("string").fillna("__MISSING__")
        fairness=fairness_diagnostics(labelled[y_col],labelled[p_col],group_values,threshold=float(threshold),min_group_size=int(min_group))
        st.dataframe(fairness,use_container_width=True,hide_index=True)
        st.caption("Group ROC-AUC/PR-AUC, calibration intercept/slope/ECE, Brier score, FPR/FNR and positive-prediction rates at the analysis-only threshold are descriptive. They are not credit-approval selection rates because no decision policy is defined. Wilson 95% intervals are shown for rates; bootstrap 95% intervals for AUC/PR-AUC/Brier; small groups are suppressed. Intersectional categories can be formed by selecting a second field. This is not a fairness certification.")
       except Exception as exc: st.error(f"Fairness audit failed: {exc}")
     else:
      st.info("No separate group field is available in this evaluation file.")
  except Exception as exc:
   st.error(f"Could not read labelled evaluation CSV: {exc}")
 else:
  st.caption("Use only a properly matured, independently held-out cohort with compatible target semantics. The current project has no verified external cohort; do not upload a mismatched dataset and label it external validation.")

 st.divider()
 st.markdown("#### Population drift and out-of-distribution screening")
 left,right=st.columns(2)
 with left:
  reference_file=st.file_uploader("Reference feature population CSV",type=["csv"],key="drift_reference")
 with right:
  current_file=st.file_uploader("Current feature population CSV",type=["csv"],key="drift_current")
 if reference_file is not None and current_file is not None:
  try:
   reference=pd.read_csv(reference_file)
   current=pd.read_csv(current_file)
   if len(reference)>500000 or len(current)>500000:
    st.error("Limit each interactive population to 500,000 rows.")
   elif st.button("Compare population distributions",key="run_drift_audit"):
    common=[x for x in feature_columns if x in reference.columns and x in current.columns]
    if not common:
     st.error("The two files have no common active model features.")
    else:
     drift=drift_report(reference[common],current[common],columns=common)
     st.markdown("**Numeric and categorical feature PSI**")
     st.dataframe(drift.sort_values("psi",ascending=False,na_position="last"),use_container_width=True,hide_index=True)
     numeric_reference=reference[common].select_dtypes(include=[np.number])
     numeric_current=current[common].reindex(columns=numeric_reference.columns)
     try:
      detector=fit_ood_detector(numeric_reference)
      ood=score_ood(detector,numeric_current)
      st.metric("Current rows flagged by reference Isolation Forest",f"{ood['ood_flag'].mean():.1%}")
      st.dataframe(ood.head(100),use_container_width=True,hide_index=True)
      st.caption("OOD flags are screening alerts, not proof of invalid records or model failure. Fit the detector on a representative, versioned training/reference population; these uploads are not persisted.")
     except Exception as exc:
      st.warning(f"OOD screening could not run: {exc}")
  except Exception as exc:
   st.error(f"Population comparison failed: {exc}")
 else:
  st.caption("Provide a versioned reference cohort and a current cohort. PSI is computed for numeric features; categorical drift requires a separate, predeclared category mapping.")
 st.info("Model version and UTC scoring timestamps are attached to batch exports. This demo does not persist applicant-level scoring history; persistent history needs a governed database, retention policy, access controls and consent.")
