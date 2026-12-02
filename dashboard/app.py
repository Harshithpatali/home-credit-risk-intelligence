"""Streamlit portfolio dashboard for Home Credit Risk Intelligence."""
from __future__ import annotations

import json
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="Home Credit | Risk Intelligence", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#0b1220 0%,#101a2b 55%,#111827 100%); color:#e5edf7;}
[data-testid="stMetric"] {background:#172338; border:1px solid #293b55; padding:16px; border-radius:14px;}
[data-testid="stSidebar"] {background:#111c2d;}
h1,h2,h3 {color:#f2f6fc;}
div[data-testid="stDataFrame"] {border:1px solid #293b55; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

API_URL = st.sidebar.text_input("FastAPI endpoint", os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
st.sidebar.caption("Connect this dashboard to your deployed FastAPI service.")
st.title("Home Credit Risk Intelligence")
st.caption("Customer-level default-risk analytics • Home Credit Default Risk dataset")
st.warning("Portfolio research demonstration only. Scores are not lending decisions, credit advice, or regulatory adverse-action reasons.")

@st.cache_data(ttl=120)
def fetch_json(url):
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    return response.json()

try:
    health = fetch_json(f"{API_URL}/health")
    report = fetch_json(f"{API_URL}/metadata")
    if not health.get("model_loaded"):
        st.error("API is reachable, but its model is not loaded. Check Render R2 environment variables and artifact keys.")
        st.stop()
except Exception as exc:
    st.error(f"Cannot reach the model API: {exc}")
    st.info("Deploy the FastAPI service first, then set API_URL in Streamlit Cloud.")
    st.stop()

selection = report.get("selection", {})
models = report.get("models", {})
chosen = selection.get("selected_model", "Not available")
metrics = models.get(chosen, {})
c1,c2,c3,c4 = st.columns(4)
c1.metric("Selected model", chosen.replace("_"," ").title())
c2.metric("Validation PR-AUC", f"{metrics.get('pr_auc', float('nan')):.4f}")
c3.metric("Validation ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.4f}")
c4.metric("Decision threshold", f"{selection.get('decision_threshold', float('nan')):.3f}")
st.caption("Metrics are from a stratified validation split, not the unlabeled Kaggle test set.")

tab1, tab2, tab3 = st.tabs(["Customer assessment", "Batch scoring", "Model evidence"])
with tab1:
    st.subheader("Assess one customer")
    st.write("Paste a JSON object containing the original engineered feature names. The API validates required fields.")
    example = {"AMT_CREDIT": 100000.0, "AMT_ANNUITY": 10000.0, "AMT_INCOME_TOTAL": 150000.0}
    raw = st.text_area("Customer feature JSON", value=json.dumps(example, indent=2), height=220)
    if st.button("Estimate default risk", type="primary"):
        try:
            payload = json.loads(raw)
            response = requests.post(f"{API_URL}/predict", json={"features":payload}, timeout=60)
            if response.ok:
                result = response.json()["predictions"][0]
                a,b,c = st.columns(3)
                a.metric("Estimated default probability", f"{result['probability_of_default']:.2%}")
                b.metric("Risk tier", result["risk_tier"])
                c.metric("Above validation threshold", "Yes" if result["above_validation_threshold"] else "No")
                st.info(response.json()["disclaimer"])
            else:
                st.error(response.text)
        except Exception as exc:
            st.error(f"Invalid input or API error: {exc}")
with tab2:
    st.subheader("Score a customer file")
    upload = st.file_uploader("Upload CSV with engineered feature columns (max 500 rows)", type=["csv"])
    if upload is not None:
        data = pd.read_csv(upload)
        st.write(f"{len(data):,} rows × {len(data.columns):,} columns")
        if len(data) > 500:
            st.error("Please upload at most 500 rows per request.")
        elif st.button("Score uploaded customers"):
            try:
                records = data.where(pd.notna(data), None).to_dict(orient="records")
                response = requests.post(f"{API_URL}/predict/batch", json={"records":records}, timeout=120)
                response.raise_for_status()
                scored = pd.concat([data.reset_index(drop=True), pd.DataFrame(response.json()["predictions"])], axis=1)
                st.dataframe(scored, use_container_width=True)
                st.download_button("Download scored CSV", scored.to_csv(index=False), "home_credit_risk_scores.csv", "text/csv")
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")
with tab3:
    st.subheader("Validation benchmark")
    metric_rows = [{"model":name, **values} for name,values in models.items()]
    if metric_rows:
        metric_frame = pd.DataFrame(metric_rows).set_index("model")
        st.dataframe(metric_frame, use_container_width=True)
        plot = px.bar(metric_frame.reset_index(), x="model", y=["roc_auc","pr_auc"], barmode="group",
                      title="Validation ranking metrics")
        st.plotly_chart(plot, use_container_width=True)
    st.subheader("Most important features")
    importance = report.get("feature_importance", [])
    if importance:
        imp = pd.DataFrame(importance).head(20).sort_values("gain_or_split_importance")
        fig = px.bar(imp, x="gain_or_split_importance", y="feature", orientation="h",
                     title="Global model feature importance (not causal)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Importance indicates model reliance, not causation or legally sufficient adverse-action reasons.")
    st.subheader("Methodology and limitations")
    st.json({"split":report.get("split"), "preprocessing":report.get("preprocessing"),
             "limitations":report.get("validation_limitations")})
