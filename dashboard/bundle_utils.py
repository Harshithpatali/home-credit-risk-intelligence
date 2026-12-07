"""Download and validate the clean application-only Streamlit inference bundle."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import boto3
import joblib

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
BUNDLE_KEY = "phase6/clean-application-benchmark/latest/application_only_inference_bundle.joblib"
REPORT_KEY = "phase6/clean-application-benchmark/latest/phase6_clean_application_benchmark_report.json"
RATIO_NAMES = {
    "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_ANNUITY", "GOODS_TO_CREDIT"
}


def download_latest_bundle(output_dir: Path) -> tuple[Path, Path]:
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing R2 environment variables: {missing}")
    client = boto3.client(
        "s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto"
    )
    bundle_path = output_dir / "home_credit_inference_bundle.joblib"
    report_path = output_dir / "phase6_clean_application_benchmark_report.json"
    client.download_file(BUCKET, BUNDLE_KEY, str(bundle_path))
    client.download_file(BUCKET, REPORT_KEY, str(report_path))
    return bundle_path, report_path


def _is_identifier_derived_feature(name: str) -> bool:
    import re

    value = str(name).strip().upper()
    canonical = re.sub(r"_\d+$", "", value)
    if canonical in {"SK_ID", "SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU", "TARGET"}:
        return True
    return bool(re.search(
        r"(?:^|_)SK_ID_(?:CURR|PREV|BUREAU)(?:_\d+)?_(?:MEAN|MIN|MAX|SUM|STD)$",
        value,
    ))


def validate_bundle(bundle_path: Path, report_path: Path) -> dict:
    bundle = joblib.load(bundle_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    required = {
        "model", "calibrator", "calibration_method", "candidate", "model_type",
        "feature_columns", "feature_count", "ratio_features", "model_version",
        "status", "training_source_sha256", "feature_scope", "uses_historical_aggregates",
        "categorical_columns", "point_in_time_status",
    }
    absent = sorted(required - set(bundle))
    if absent:
        raise ValueError(f"Bundle is missing keys: {absent}")
    columns = [str(column) for column in bundle["feature_columns"]]
    if len(columns) != bundle["feature_count"] or len(columns) != len(set(columns)):
        raise ValueError("Feature schema is inconsistent.")
    contaminated = [column for column in columns if _is_identifier_derived_feature(column)]
    if contaminated:
        raise ValueError(f"Identifier-derived features are forbidden in the scorer: {contaminated[:10]}")
    if "DAYS_EMPLOYED_ANOMALY" not in columns:
        raise ValueError(
            "Application scorer is missing the documented DAYS_EMPLOYED_ANOMALY sentinel flag."
        )
    if bundle["feature_scope"] != "application_only" or bundle["uses_historical_aggregates"] is not False:
        raise ValueError("Streamlit only accepts the application-only model bundle.")
    if bundle["model_type"] not in {"lightgbm", "catboost"}:
        raise ValueError(f"Unsupported inference model type: {bundle['model_type']}")
    if bundle["model_type"] == "catboost":
        if not bundle["categorical_columns"]:
            raise ValueError("CatBoost bundle has no declared categorical feature schema.")
        if not set(bundle["categorical_columns"]).issubset(set(columns)):
            raise ValueError("CatBoost categorical columns do not match the model schema.")
    if set(bundle["ratio_features"]) - RATIO_NAMES:
        raise ValueError("Bundle declares unsupported application ratios.")
    if not set(bundle["ratio_features"]).issubset(set(columns)):
        raise ValueError("Bundle ratio features do not match its feature schema.")
    if bundle["calibration_method"] == "sigmoid" and bundle["calibrator"] is None:
        raise ValueError("Sigmoid calibration declared without a calibrator.")
    if bundle["threshold"] is not None:
        raise ValueError("This portfolio scorer must not define a lending decision threshold.")

    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    if report.get("bundle", {}).get("sha256") != digest:
        raise ValueError("Bundle checksum does not match the Phase 6 report.")
    if report.get("promotion_decision") != "application_only_portfolio_bundle_published_not_approved_for_lending":
        raise ValueError("Phase 6 report does not declare the expected portfolio-only release state.")
    sentinel_evidence = report.get("feature_integrity", {}).get("employment_sentinel", {})
    if (
        sentinel_evidence.get("value") != 365243
        or sentinel_evidence.get("derived_flag") != "DAYS_EMPLOYED_ANOMALY"
        or sentinel_evidence.get("raw_data_modified") is not False
    ):
        raise ValueError("Phase 6 report is missing the approved employment-sentinel evidence.")
    quality_filters = report.get("protocol", {}).get("feature_quality_filters", {})
    required_quality_policies = {"baseline", "missing_99_5", "low_info_98"}
    if not required_quality_policies.issubset(quality_filters):
        raise ValueError("Phase 6 report is missing fold-local feature-quality filter evidence.")
    required_sensitivity_candidates = {
        "lgbm_application_missing_99_5_sensitivity",
        "lgbm_application_low_info_98_sensitivity",
    }
    if not required_sensitivity_candidates.issubset(report.get("candidates", {})):
        raise ValueError("Phase 6 report is missing predeclared feature-quality sensitivity candidates.")
    return {
        "candidate": bundle["candidate"],
        "model_type": bundle["model_type"],
        "feature_count": bundle["feature_count"],
        "calibration_method": bundle["calibration_method"],
        "bundle_bytes": bundle_path.stat().st_size,
        "bundle_sha256": digest,
        "report_run_id": report.get("run_id"),
        "point_in_time_status": bundle["point_in_time_status"],
    }
