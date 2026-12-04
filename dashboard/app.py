"""Streamlit-only Home Credit inference dashboard.

Loads a versioned local inference bundle from artifacts/ and never calls an external
prediction API. The app remains deployable while the audited model bundle is pending.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
MANIFEST_PATH = ARTIFACT_DIR / "model_manifest.json"
REPORT_PATH = ARTIFACT_DIR / "model_report.json"
DISCLAIMER = (
    "Portfolio research demonstration only. Scores are not lending decisions, "
    "credit advice, eligibility determinations, or regulatory adverse-action reasons."
)

st.set_page_config(page_title="Home Credit | Risk Intelligence", page_icon="📊", layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#0b1220 0%,#101a2b 55%,#111827 100%);color:#e5edf7;}
[data-testid="stMetric"] {background:#172338;border:1px solid #293b55;padding:16px;border-radius:14px;}
[data-testid="stSidebar"] {background:#111c2d;}
h1,h2,h3 {color:#f2f6fc;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the local model…")
def load_bundle(model_path: str, manifest_path: str, report_path: str, model_mtime: float):
    del model_mtime
    model = joblib.load(model_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    report_file = Path(report_path)
    report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.exists() else {}
    return model, manifest, report


def prepare_features(frame: pd.DataFrame, columns: list[str]):
    data = frame.copy().drop(columns=["SK_ID_CURR", "TARGET"], errors="ignore")
    unexpected = sorted(set(data.columns) - set(columns))
    if unexpected:
        raise ValueError(f"Unexpected input columns: {unexpected[:20]}")
    missing = [column for column in columns if column not in data.columns]
    for column in missing:
        data[column] = np.nan
    data = data.reindex(columns=columns)
    for column in data.select_dtypes(include=["number"]).columns:
        data[column] = data[column].replace([np.inf, -np.inf], np.nan)
    return data, missing


def predict_probabilities(model, frame: pd.DataFrame, manifest: dict):
    raw = np.asarray(model.predict_proba(frame))[:, 1]
    if manifest.get("calibration_status") == "cross_fitted_calibrator_attached":
        calibrator_path = ARTIFACT_DIR / manifest.get("calibrator_file", "calibration.joblib")
        if not calibrator_path.exists():
            raise FileNotFoundError(f"Declared calibrator is missing: {calibrator_path.name}")
        calibrator = joblib.load(calibrator_path)
        if hasattr(calibrator, "predict_proba"):
            return np.asarray(calibrator.predict_proba(raw.reshape(-1, 1)))[:, 1]
        if hasattr(calibrator, "predict"):
            return np.asarray(calibrator.predict(raw))
        raise TypeError("Unsupported calibrator interface.")
    return raw


st.title("Home Credit Risk Intelligence")
st.caption("Home Credit Default Risk • Local Python inference • Streamlit Community Cloud")
st.warning(DISCLAIMER)

if not MODEL_PATH.exists() or not MANIFEST_PATH.exists():
    st.info(
        "**Model bundle pending.** The dashboard is ready to deploy. Predictions will "
        "unlock after the audited model bundle is committed to artifacts/."
    )
    st.caption("Required: artifacts/model.joblib and artifacts/model_manifest.json. "
               "The model report is optional.")
    st.stop()

try:
    model, manifest, report = load_bundle(
        str(MODEL_PATH), str(MANIFEST_PATH), str(REPORT_PATH), MODEL_PATH.stat().st_mtime
    )
    feature_columns = manifest.get("feature_columns") or getattr(model, "feature_names_in_", None)
    if feature_columns is None:
        raise ValueError("Manifest must declare feature_columns or model must expose feature_names_in_.")
    feature_columns = [str(column) for column in feature_columns]
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Model feature schema is empty or contains duplicate names.")
except Exception as exc:
    st.error(f"Model bundle could not be loaded: {type(exc).__name__}: {exc}")
    st.stop()

model_name = manifest.get("model_name", "LightGBM")
model_version = manifest.get("model_version", "unversioned")
calibration_status = manifest.get("calibration_status", "not_calibrated")
st.sidebar.header("Model bundle")
st.sidebar.write(f"**Model:** {model_name}")
st.sidebar.write(f"**Version:** {model_version}")
st.sidebar.write(f"**Features:** {len(feature_columns):,}")
st.sidebar.write(f"**Calibration:** {calibration_status.replace('_', ' ')}")
st.sidebar.caption("Model loaded from this repository and cached in the Streamlit process.")

single_tab, batch_tab, evidence_tab = st.tabs(["Single customer", "Batch scoring", "Model evidence"])
with single_tab:
    st.subheader("Score one applicant")
    st.caption("Provide the engineered feature columns used during training. Omitted columns are supplied as null and handled by the fitted preprocessing pipeline.")
    raw_json = st.text_area("Applicant feature JSON", value="{}", height=220)
    if st.button("Estimate risk score", type="primary"):
        try:
            payload = json.loads(raw_json)
            if not isinstance(payload, dict):
                raise ValueError("Input must be a single JSON object.")
            frame, missing = prepare_features(pd.DataFrame([payload]), feature_columns)
            probability = float(predict_probabilities(model, frame, manifest)[0])
            st.metric("Estimated probability of payment difficulties", f"{probability:.2%}")
            if calibration_status != "cross_fitted_calibrator_attached":
                st.warning("Raw model score: calibration is not attached. Interpret probability values cautiously.")
            if missing:
                st.warning(f"{len(missing)} feature columns were omitted and supplied as null.")
            st.caption(f"Model version: {model_version}")
            st.info(DISCLAIMER)
        except Exception as exc:
            st.error(f"Could not score this applicant: {exc}")

with batch_tab:
    st.subheader("Batch scoring")
    upload = st.file_uploader("Upload CSV with engineered model features", type=["csv"])
    if upload is not None:
        try:
            data = pd.read_csv(upload)
            st.write(f"{len(data):,} applicants × {len(data.columns):,} uploaded columns")
            if len(data) == 0:
                st.error("The uploaded file is empty.")
            elif len(data) > 5000:
                st.error("For this free-tier demo, upload at most 5,000 rows.")
            elif st.button("Score uploaded applicants"):
                frame, missing = prepare_features(data, feature_columns)
                scored = data.copy()
                scored["estimated_probability"] = predict_probabilities(model, frame, manifest)
                st.dataframe(scored.head(1000), use_container_width=True)
                st.download_button("Download scored CSV", scored.to_csv(index=False),
                                   "home_credit_risk_scores.csv", "text/csv")
                if missing:
                    st.warning(f"{len(missing)} feature columns were absent and supplied as null.")
                if calibration_status != "cross_fitted_calibrator_attached":
                    st.warning("Scores are uncalibrated raw model outputs.")
                st.info(DISCLAIMER)
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")

with evidence_tab:
    st.subheader("Model validation evidence")
    st.write({
        "model_name": model_name,
        "model_version": model_version,
        "feature_count": len(feature_columns),
        "calibration_status": calibration_status,
        "threshold_status": manifest.get("threshold_status", "not_approved"),
        "source_artifact": manifest.get("source_artifact", "not specified"),
    })
    if report:
        st.json(report)
    else:
        st.info("No model report is bundled yet.")
    st.caption("No lending threshold is displayed unless a later audited manifest explicitly supplies an approved policy.")
