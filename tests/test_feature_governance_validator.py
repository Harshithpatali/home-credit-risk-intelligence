"""Tests for fail-closed point-in-time feature governance."""
import csv

import pytest

from scripts.validate_feature_availability_audit import validate_register


def _write(path, rows):
    fields = [
        "feature", "source", "available_at_decision", "evidence_required",
        "evidence_reference", "reviewer", "review_date", "proxy_risk_flag", "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_current_125_feature_register_is_fail_closed():
    report = validate_register()
    assert report["feature_count"] == 125
    assert report["not_verified"] == 125
    assert report["verified_pre_decision"] == 0
    assert report["release_ready"] is False
    assert report["release_decision"] == "BLOCKED"


def test_verified_feature_requires_evidence_reviewer_and_date(tmp_path):
    path = tmp_path / "audit.csv"
    _write(path, [{
        "feature": "F1", "source": "source", "available_at_decision": "VERIFIED_PRE_DECISION",
        "evidence_required": "timestamp proof", "evidence_reference": "",
        "reviewer": "", "review_date": "", "proxy_risk_flag": "NOT_FLAGGED", "notes": "",
    }])
    with pytest.raises(ValueError, match="lack traceable evidence"):
        validate_register(path)


def test_excluded_feature_requires_traceable_review(tmp_path):
    path = tmp_path / "audit.csv"
    _write(path, [{
        "feature": "F1", "source": "source", "available_at_decision": "EXCLUDED",
        "evidence_required": "post-decision field", "evidence_reference": "r2://audit/source.json",
        "reviewer": "Independent reviewer", "review_date": "2026-12-09",
        "proxy_risk_flag": "NOT_FLAGGED", "notes": "",
    }])
    report = validate_register(path)
    assert report["excluded"] == 1
    assert report["release_ready"] is False


def test_invalid_status_and_duplicate_features_fail(tmp_path):
    path = tmp_path / "audit.csv"
    base = {
        "feature": "F1", "source": "source", "available_at_decision": "APPROVED",
        "evidence_required": "proof", "evidence_reference": "", "reviewer": "",
        "review_date": "", "proxy_risk_flag": "NOT_FLAGGED", "notes": "",
    }
    _write(path, [base, dict(base)])
    with pytest.raises(ValueError, match="duplicate features"):
        validate_register(path)
