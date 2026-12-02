"""FastAPI scoring service. Model artifacts are downloaded from private R2 at startup."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import boto3
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
MODEL_KEY = os.getenv("MODEL_R2_KEY", "models/latest/model.joblib")
REPORT_KEY = os.getenv("MODEL_REPORT_R2_KEY", "models/latest/model_report.json")

app = FastAPI(title="Home Credit Risk Intelligence API", version="1.0.0",
              description="Predictive credit-default risk scoring demo; not a lending decision engine.")
_pipeline = None
_report: dict[str, Any] = {}


class ScoreRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Feature values for one customer; omit SK_ID_CURR.")


class BatchScoreRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)


def _s3():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def _load():
    global _pipeline, _report
    s3 = _s3()
    with tempfile.TemporaryDirectory(prefix="home-credit-api-") as temp:
        model_path = Path(temp) / "model.joblib"
        s3.download_file(BUCKET, MODEL_KEY, str(model_path))
        _pipeline = joblib.load(model_path)
    try:
        response = s3.get_object(Bucket=BUCKET, Key=REPORT_KEY)
        _report = json.loads(response["Body"].read())
    except Exception:
        _report = {}


@app.on_event("startup")
def startup_event():
    if os.getenv("SKIP_MODEL_LOAD", "false").lower() != "true":
        _load()


def _score(records: list[dict[str, Any]]):
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check R2 configuration and artifact availability.")
    frame = pd.DataFrame(records)
    if "SK_ID_CURR" in frame:
        frame = frame.drop(columns=["SK_ID_CURR"])
    expected = list(_pipeline.named_steps["preprocess"].feature_names_in_)
    missing = sorted(set(expected) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(expected))
    if missing:
        raise HTTPException(status_code=422, detail={"message": "Missing model features", "missing_features": missing[:50], "missing_count": len(missing)})
    frame = frame[expected]
    probability = _pipeline.predict_proba(frame)[:, 1]
    threshold = float(_report.get("selection", {}).get("decision_threshold", 0.5))
    output = []
    for p in probability:
        tier = "Low" if p < 0.05 else "Moderate" if p < 0.15 else "High" if p < 0.30 else "Very high"
        output.append({"probability_of_default": float(p), "risk_tier": tier,
                       "above_validation_threshold": bool(p >= threshold)})
    return {"predictions": output, "ignored_extra_features": extra[:50],
            "decision_threshold": threshold,
            "disclaimer": "Predictive estimate for portfolio demonstration only; not a credit approval or adverse-action decision."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _pipeline is not None}


@app.get("/metadata")
def metadata():
    if not _report:
        raise HTTPException(status_code=503, detail="Model report is unavailable.")
    return _report


@app.post("/predict")
def predict(request: ScoreRequest):
    return _score([request.features])


@app.post("/predict/batch")
def predict_batch(request: BatchScoreRequest):
    return _score(request.records)
