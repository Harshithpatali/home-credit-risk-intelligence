import hashlib
import json
import joblib
import pytest
from dashboard.bundle_utils import validate_bundle

class DummyModel:
    pass

def test_bundle_validation_checks_schema_and_report_checksum(tmp_path):
    bundle={"model":DummyModel(),"calibrator":None,"calibration_method":"raw",
      "candidate":"ratio_enhanced",
      "feature_columns":["AMT_CREDIT","AMT_INCOME_TOTAL","AMT_ANNUITY","AMT_GOODS_PRICE",
        "CREDIT_TO_INCOME","ANNUITY_TO_INCOME","CREDIT_TO_ANNUITY","GOODS_TO_CREDIT"],
      "feature_count":8,"ratio_features":["CREDIT_TO_INCOME","ANNUITY_TO_INCOME",
        "CREDIT_TO_ANNUITY","GOODS_TO_CREDIT"],"model_version":"test",
      "status":"portfolio_demo_not_approved_for_lending","training_source_sha256":"abc"}
    bp=tmp_path/"bundle.joblib"
    joblib.dump(bundle,bp)
    report={"run_id":"test","bundle":{"sha256":hashlib.sha256(bp.read_bytes()).hexdigest()}}
    rp=tmp_path/"report.json"
    rp.write_text(json.dumps(report))
    result=validate_bundle(bp,rp)
    assert result["feature_count"]==8
    assert result["candidate"]=="ratio_enhanced"

def test_bundle_validation_rejects_missing_ratio_features(tmp_path):
    bundle={"model":DummyModel(),"calibrator":None,"calibration_method":"raw",
      "candidate":"ratio_enhanced","feature_columns":["AMT_CREDIT"],"feature_count":1,
      "ratio_features":[],"model_version":"test","status":"demo","training_source_sha256":"abc"}
    bp=tmp_path/"bundle.joblib"; joblib.dump(bundle,bp)
    rp=tmp_path/"report.json"; rp.write_text(json.dumps({"bundle":{"sha256":hashlib.sha256(bp.read_bytes()).hexdigest()}}))
    with pytest.raises(ValueError,match="four engineered ratios"):
        validate_bundle(bp,rp)
