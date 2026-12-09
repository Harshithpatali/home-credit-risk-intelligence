from scripts.prune_r2_artifacts import preserve_r2_key


def test_preserves_immutable_raw_sources_and_ingestion_manifest():
    assert preserve_r2_key("raw/application_train.csv")
    assert preserve_r2_key("raw/bureau.csv")
    assert preserve_r2_key("metadata/ingestion_manifest.json")


def test_preserves_current_processed_and_feature_outputs():
    assert preserve_r2_key("processed/application_train.parquet")
    assert preserve_r2_key("processed/latest/reports/processed_manifest.json")
    assert preserve_r2_key("features/latest/features_train.parquet")


def test_preserves_latest_dashboard_and_audit_evidence():
    assert preserve_r2_key("analysis/latest/eda_report.json")
    assert preserve_r2_key("audit/latest/audit_report.json")
    assert preserve_r2_key("phase1-audit/latest/phase1_data_quality_report.json")
    assert preserve_r2_key("phase1-audit/followup/latest/relationship_checks.csv")
    assert preserve_r2_key(
        "phase6/clean-application-benchmark/latest/application_only_inference_bundle.joblib"
    )


def test_prunes_historical_runs_and_superseded_model_artifacts():
    assert not preserve_r2_key("analysis/runs/20261201/eda_report.json")
    assert not preserve_r2_key("processed/runs/20261201/reports/processed_manifest.json")
    assert not preserve_r2_key("features/runs/20261201/features_train.parquet")
    assert not preserve_r2_key("phase2/latest/lightgbm_phase2_model.joblib")
    assert not preserve_r2_key("phase4/frozen/latest/frozen_model_manifest.json")
    assert not preserve_r2_key("phase5/decision_policy/latest/decision_policy_report.json")
    assert not preserve_r2_key("models/latest/model.joblib")
    assert not preserve_r2_key("predictions/latest/test_risk_scores.parquet")
