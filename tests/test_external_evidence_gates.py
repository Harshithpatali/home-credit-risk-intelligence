from __future__ import annotations

import pytest

from scripts.phase4_nested_validation import require_external_manifest


def valid_manifest():
    return {
        "source_name": "licensed lender cohort",
        "source_documentation_uri": "https://example.org/data-dictionary",
        "license_or_access_basis": "Written data-owner permission REF-123",
        "cohort_start_date": "2025-01-01",
        "cohort_end_date": "2025-12-31",
        "target_name": "TARGET",
        "target_definition": "Owner-confirmed Home Credit TARGET definition",
        "target_observation_window": "Owner-documented complete observation window",
        "target_maturity_confirmed": True,
        "features_available_at_application": True,
        "feature_pipeline_version": "git:0123456789abcdef",
        "independent_of_home_credit_train": True,
        "reviewed_for_target_compatibility": True,
        "evidence_bundle_r2_key": "external/evidence/bundle.json",
        "reviewer": "Independent data governance reviewer",
        "reviewed_at_utc": "2026-12-04T00:00:00Z",
        "feature_schema_sha256": "a" * 64,
        "point_in_time_audit_status": "passed",
    }


def test_external_manifest_accepts_complete_attestation():
    require_external_manifest(valid_manifest())


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_maturity_confirmed", False),
        ("features_available_at_application", False),
        ("independent_of_home_credit_train", False),
        ("reviewed_for_target_compatibility", False),
        ("point_in_time_audit_status", "not_proven"),
        ("reviewed_at_utc", "2026-12-04"),
        ("feature_schema_sha256", "not-a-digest"),
    ],
)
def test_external_manifest_rejects_failed_or_invalid_gate(field, value):
    manifest = valid_manifest()
    manifest[field] = value
    with pytest.raises(ValueError):
        require_external_manifest(manifest)


def test_external_manifest_rejects_missing_evidence_reference():
    manifest = valid_manifest()
    del manifest["evidence_bundle_r2_key"]
    with pytest.raises(ValueError):
        require_external_manifest(manifest)
