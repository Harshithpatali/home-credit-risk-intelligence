"""Post-publish audit for the Phase 6 application-only inference bundle.

This script does not retrain or change the model. It verifies the downloaded bundle,
executes the real inference path on deterministic synthetic schema-complete fixtures,
and exports LightGBM gain/split importance aggregated to original input fields.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from dashboard.bundle_utils import validate_bundle
from dashboard.inference import predict_probabilities, prepare_features

BUNDLE_PATH = ROOT / "artifacts" / "home_credit_inference_bundle.joblib"
REPORT_PATH = ROOT / "artifacts" / "phase6_clean_application_benchmark_report.json"
OUTPUT_PATH = ROOT / "artifacts" / "phase6_inference_audit.json"


def _is_missing_scalar(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _map_transformed_feature(name: str, raw_features: list[str]) -> str:
    """Map sklearn transformed names, including one-hot levels, to source fields."""
    value = str(name)
    if "__" in value:
        value = value.split("__", 1)[1]
    if value.startswith("missingindicator_"):
        value = value[len("missingindicator_"):]
    matches = [
        feature for feature in raw_features
        if value == feature or value.startswith(feature + "_")
    ]
    if not matches:
        raise ValueError(f"Could not map transformed feature to an input field: {name}")
    return max(matches, key=len)


def summarize_feature_importance(bundle: dict) -> dict:
    """Aggregate LightGBM gain and split importance back to original input fields."""
    pipeline = bundle["model"]
    if not hasattr(pipeline, "named_steps"):
        raise TypeError("Expected the Phase 6 LightGBM sklearn Pipeline.")
    if "preprocess" not in pipeline.named_steps or "model" not in pipeline.named_steps:
        raise ValueError("LightGBM pipeline is missing preprocess/model steps.")

    preprocessor = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    if not hasattr(estimator, "booster_"):
        raise ValueError("The fitted LightGBM estimator has no booster.")
    transformed_names = list(preprocessor.get_feature_names_out())
    booster = estimator.booster_
    gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=float)
    split = np.asarray(booster.feature_importance(importance_type="split"), dtype=float)
    if len(transformed_names) != len(gain) or len(gain) != len(split):
        raise ValueError("Feature names and LightGBM importance arrays have different lengths.")
    if not np.isfinite(gain).all() or not np.isfinite(split).all():
        raise ValueError("Feature importance contains non-finite values.")

    raw_features = [str(x) for x in bundle["feature_columns"]]
    by_feature = {
        name: {"gain": 0.0, "split": 0.0}
        for name in raw_features
    }
    for transformed, gain_value, split_value in zip(transformed_names, gain, split):
        raw_name = _map_transformed_feature(transformed, raw_features)
        by_feature[raw_name]["gain"] += float(gain_value)
        by_feature[raw_name]["split"] += float(split_value)

    total_gain = float(sum(v["gain"] for v in by_feature.values()))
    total_split = float(sum(v["split"] for v in by_feature.values()))
    if total_gain <= 0 or total_split <= 0:
        raise ValueError("The fitted model returned zero total gain or split importance.")

    rows = []
    for name, values in by_feature.items():
        rows.append({
            "feature": name,
            "gain": values["gain"],
            "gain_share_pct": 100.0 * values["gain"] / total_gain,
            "split": int(values["split"]),
            "split_share_pct": 100.0 * values["split"] / total_split,
        })
    rows.sort(key=lambda row: (row["gain"], row["split"]), reverse=True)
    return {
        "method": "LightGBM gain and split importance; one-hot levels aggregated to source field",
        "raw_feature_count": len(raw_features),
        "transformed_feature_count": len(transformed_names),
        "total_gain": total_gain,
        "total_split": int(total_split),
        "top_20_by_gain": rows[:20],
        "all_features_by_gain": rows,
        "interpretation_note": (
            "Importance is a model-dependence diagnostic, not a causal effect, "
            "fairness certification, or lending-policy justification."
        ),
    }


def build_synthetic_smoke_cases(bundle: dict) -> pd.DataFrame:
    """Build 3 deterministic, schema-complete fixtures using observed categories."""
    pipeline = bundle["model"]
    preprocessor = pipeline.named_steps["preprocess"]
    transformers = {
        name: (transformer, list(columns))
        for name, transformer, columns in preprocessor.transformers_
        if name in {"numeric", "categorical"}
    }
    if "numeric" not in transformers or "categorical" not in transformers:
        raise ValueError("Unexpected LightGBM preprocessing structure.")

    numeric_columns = transformers["numeric"][1]
    categorical_columns = transformers["categorical"][1]
    category_pipeline = preprocessor.named_transformers_["categorical"]
    encoder = category_pipeline.named_steps["onehot"]
    categories_by_column = {}
    for column, categories in zip(categorical_columns, encoder.categories_):
        usable = [value for value in categories if not _is_missing_scalar(value)]
        if not usable:
            raise ValueError(f"No observed encoder category is available for {column}.")
        categories_by_column[column] = usable[0]

    feature_columns = [str(x) for x in bundle["feature_columns"]]
    scenarios = [
        {
            "AMT_INCOME_TOTAL": 150000.0, "AMT_CREDIT": 500000.0,
            "AMT_ANNUITY": 25000.0, "AMT_GOODS_PRICE": 450000.0,
            "CNT_CHILDREN": 0.0, "DAYS_BIRTH": -16000.0,
            "DAYS_EMPLOYED": -2500.0, "DAYS_REGISTRATION": -3000.0,
            "DAYS_ID_PUBLISH": -5000.0, "OWN_CAR_AGE": 5.0,
            "CNT_FAM_MEMBERS": 2.0, "REGION_POPULATION_RELATIVE": 0.02,
            "REGION_RATING_CLIENT": 2.0, "REGION_RATING_CLIENT_W_CITY": 2.0,
            "HOUR_APPR_PROCESS_START": 12.0,
            "EXT_SOURCE_1": 0.55, "EXT_SOURCE_2": 0.60, "EXT_SOURCE_3": 0.50,
        },
        {
            "AMT_INCOME_TOTAL": 90000.0, "AMT_CREDIT": 900000.0,
            "AMT_ANNUITY": 55000.0, "AMT_GOODS_PRICE": 800000.0,
            "CNT_CHILDREN": 1.0, "DAYS_BIRTH": -12500.0,
            "DAYS_EMPLOYED": 365243.0, "DAYS_EMPLOYED_ANOMALY": 1.0, "DAYS_REGISTRATION": -1200.0,
            "DAYS_ID_PUBLISH": -2500.0, "OWN_CAR_AGE": 10.0,
            "CNT_FAM_MEMBERS": 3.0, "REGION_POPULATION_RELATIVE": 0.01,
            "REGION_RATING_CLIENT": 3.0, "REGION_RATING_CLIENT_W_CITY": 3.0,
            "HOUR_APPR_PROCESS_START": 18.0,
            "EXT_SOURCE_1": 0.20, "EXT_SOURCE_2": 0.25, "EXT_SOURCE_3": 0.30,
        },
        {
            "AMT_INCOME_TOTAL": 350000.0, "AMT_CREDIT": 250000.0,
            "AMT_ANNUITY": 15000.0, "AMT_GOODS_PRICE": 200000.0,
            "CNT_CHILDREN": 0.0, "DAYS_BIRTH": -22000.0,
            "DAYS_EMPLOYED": -800.0, "DAYS_REGISTRATION": -7000.0,
            "DAYS_ID_PUBLISH": -8000.0, "OWN_CAR_AGE": 2.0,
            "CNT_FAM_MEMBERS": 1.0, "REGION_POPULATION_RELATIVE": 0.03,
            "REGION_RATING_CLIENT": 1.0, "REGION_RATING_CLIENT_W_CITY": 1.0,
            "HOUR_APPR_PROCESS_START": 9.0,
            "EXT_SOURCE_1": 0.85, "EXT_SOURCE_2": 0.80, "EXT_SOURCE_3": 0.75,
        },
    ]

    rows = []
    for scenario in scenarios:
        row = {column: 0.0 for column in numeric_columns}
        row.update(categories_by_column)
        row.update({k: v for k, v in scenario.items() if k in feature_columns})
        rows.append(row)
    frame = pd.DataFrame(rows).reindex(columns=feature_columns)
    if len(frame) != 3 or frame.isna().all(axis=1).any():
        raise ValueError("Synthetic inference fixture is incomplete.")
    return frame


def run_audit() -> dict:
    if not BUNDLE_PATH.exists() or not REPORT_PATH.exists():
        raise FileNotFoundError("Published Streamlit bundle or its Phase 6 report is missing.")
    validation = validate_bundle(BUNDLE_PATH, REPORT_PATH)
    bundle = joblib.load(BUNDLE_PATH)
    digest = hashlib.sha256(BUNDLE_PATH.read_bytes()).hexdigest()

    raw_fixture = build_synthetic_smoke_cases(bundle)
    prepared, missing = prepare_features(raw_fixture, bundle)
    if missing:
        raise ValueError(f"Smoke fixtures unexpectedly omitted model features: {missing}")
    raw_matrix = np.asarray(bundle["model"].predict_proba(prepared), dtype=float)
    calibrated = np.asarray(predict_probabilities(bundle, prepared), dtype=float)
    if raw_matrix.shape != (3, 2):
        raise ValueError(f"Raw model prediction shape was {raw_matrix.shape}, expected (3, 2).")
    if calibrated.shape != (3,):
        raise ValueError(f"Calibrated probability shape was {calibrated.shape}, expected (3,).")
    if not np.isfinite(raw_matrix).all() or not np.isfinite(calibrated).all():
        raise ValueError("Inference smoke test returned non-finite predictions.")
    if ((raw_matrix < 0) | (raw_matrix > 1)).any():
        raise ValueError("Raw model probabilities fell outside [0, 1].")
    if ((calibrated < 0) | (calibrated > 1)).any():
        raise ValueError("Calibrated probabilities fell outside [0, 1].")

    importance = summarize_feature_importance(bundle)
    report = {
        "audit_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "bundle": {
            "file": BUNDLE_PATH.name,
            "sha256": digest,
            "model_type": validation["model_type"],
            "candidate": validation["candidate"],
            "feature_count": validation["feature_count"],
            "calibration_method": validation["calibration_method"],
            "status": bundle["status"],
            "point_in_time_status": validation["point_in_time_status"],
        },
        "inference_smoke_test": {
            "status": "passed",
            "fixture_source": "deterministic synthetic schema-complete cases; not real applicants",
            "rows": int(len(raw_fixture)),
            "prepared_feature_count": int(prepared.shape[1]),
            "missing_required_columns": missing,
            "raw_probability_min": float(raw_matrix[:, 1].min()),
            "raw_probability_max": float(raw_matrix[:, 1].max()),
            "calibrated_probability_min": float(calibrated.min()),
            "calibrated_probability_max": float(calibrated.max()),
            "calibrated_probabilities": [
                {"case": f"synthetic_case_{index + 1}", "probability": float(value)}
                for index, value in enumerate(calibrated)
            ],
            "sentinel_case_exercised": bool(
                raw_fixture["DAYS_EMPLOYED"].eq(365243).any()
            ) if "DAYS_EMPLOYED" in raw_fixture else False,
        },
        "feature_importance": importance,
        "limitations": [
            "Synthetic smoke cases verify the real model and calibration code path, not empirical predictive performance.",
            "Application-only feature timing has not been independently audited.",
            "This bundle is a portfolio demonstration and is not approved for lending decisions.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("PHASE6_INFERENCE_AUDIT", json.dumps({
        "status": report["status"],
        "bundle_sha256": digest,
        "candidate": validation["candidate"],
        "feature_count": validation["feature_count"],
        "smoke_rows": len(raw_fixture),
        "probability_range": [
            report["inference_smoke_test"]["calibrated_probability_min"],
            report["inference_smoke_test"]["calibrated_probability_max"],
        ],
        "top_features": importance["top_20_by_gain"][:10],
    }, sort_keys=True))
    return report


if __name__ == "__main__":
    run_audit()
