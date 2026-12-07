import hashlib
import json

import joblib
import pytest

from dashboard.bundle_utils import validate_bundle


class DummyModel:
    classes_ = [0, 1]

    def predict_proba(self, frame):
        return [[0.8, 0.2] for _ in range(len(frame))]


def make_valid_bundle():
    columns = [
        "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "DAYS_EMPLOYED", "DAYS_EMPLOYED_ANOMALY",
        "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_ANNUITY", "GOODS_TO_CREDIT",
    ]
    return {
        "model": DummyModel(),
        "calibrator": DummyModel(),
        "calibration_method": "sigmoid",
        "candidate": "lgbm_application_all",
        "model_type": "lightgbm",
        "feature_columns": columns,
        "feature_count": len(columns),
        "ratio_features": [
            "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME",
            "CREDIT_TO_ANNUITY", "GOODS_TO_CREDIT",
        ],
        "categorical_columns": [],
        "model_version": "test",
        "status": "portfolio_demo_not_approved_for_lending",
        "training_source_sha256": "a" * 64,
        "feature_scope": "application_only",
        "uses_historical_aggregates": False,
        "point_in_time_status": "application_table_only_timing_not_independently_audited",
        "threshold": None,
    }


def write_bundle_and_report(tmp_path, bundle):
    bundle_path = tmp_path / "bundle.joblib"
    report_path = tmp_path / "report.json"
    joblib.dump(bundle, bundle_path)
    report = {
        "run_id": "test",
        "promotion_decision": "application_only_portfolio_bundle_published_not_approved_for_lending",
        "feature_integrity": {
            "employment_sentinel": {
                "value": 365243,
                "derived_flag": "DAYS_EMPLOYED_ANOMALY",
                "raw_data_modified": False,
            }
        },
        "protocol": {
            "feature_quality_filters": {
                "baseline": "fold-local constants",
                "missing_99_5": "fold-local >=99.5% missing",
                "low_info_98": "fold-local >=98% missing and <=3 observed values",
            }
        },
        "candidates": {
            "lgbm_application_missing_99_5_sensitivity": {},
            "lgbm_application_low_info_98_sensitivity": {},
        },
        "bundle": {"sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest()},
    }
    report_path.write_text(json.dumps(report))
    return bundle_path, report_path


def test_bundle_validation_accepts_clean_application_only_scorer(tmp_path):
    bundle_path, report_path = write_bundle_and_report(tmp_path, make_valid_bundle())
    result = validate_bundle(bundle_path, report_path)
    assert result["feature_count"] == 10
    assert result["model_type"] == "lightgbm"
    assert result["point_in_time_status"] == "application_table_only_timing_not_independently_audited"


def test_bundle_validation_rejects_bundle_missing_employment_sentinel_flag(tmp_path):
    bundle = make_valid_bundle()
    bundle["feature_columns"].remove("DAYS_EMPLOYED_ANOMALY")
    bundle["feature_count"] = len(bundle["feature_columns"])
    bundle_path, report_path = write_bundle_and_report(tmp_path, bundle)
    with pytest.raises(ValueError, match="DAYS_EMPLOYED_ANOMALY"):
        validate_bundle(bundle_path, report_path)


def test_bundle_validation_rejects_identifier_derived_features(tmp_path):
    bundle = make_valid_bundle()
    bundle["feature_columns"].append("credit_card_balance_sk_id_curr_1_mean")
    bundle["feature_count"] = len(bundle["feature_columns"])
    bundle_path, report_path = write_bundle_and_report(tmp_path, bundle)
    with pytest.raises(ValueError, match="Identifier-derived"):
        validate_bundle(bundle_path, report_path)


def test_bundle_validation_rejects_historical_aggregates(tmp_path):
    bundle = make_valid_bundle()
    bundle["uses_historical_aggregates"] = True
    bundle_path, report_path = write_bundle_and_report(tmp_path, bundle)
    with pytest.raises(ValueError, match="application-only"):
        validate_bundle(bundle_path, report_path)


def test_bundle_validation_rejects_unknown_model_type(tmp_path):
    bundle = make_valid_bundle()
    bundle["model_type"] = "unknown"
    bundle_path, report_path = write_bundle_and_report(tmp_path, bundle)
    with pytest.raises(ValueError, match="Unsupported inference model type"):
        validate_bundle(bundle_path, report_path)


def test_bundle_validation_rejects_a_decision_threshold(tmp_path):
    bundle = make_valid_bundle()
    bundle["threshold"] = 0.15
    bundle_path, report_path = write_bundle_and_report(tmp_path, bundle)
    with pytest.raises(ValueError, match="must not define a lending decision threshold"):
        validate_bundle(bundle_path, report_path)


def test_bundle_validation_rejects_checksum_mismatch(tmp_path):
    bundle_path, report_path = write_bundle_and_report(tmp_path, make_valid_bundle())
    report = json.loads(report_path.read_text())
    report["bundle"]["sha256"] = "0" * 64
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="checksum"):
        validate_bundle(bundle_path, report_path)
