import numpy as np
import pandas as pd
import pytest

from dashboard.reliability import (
    calibration_by_fold, calibration_diagnostics, drift_report, fairness_diagnostics, feature_timing_gate,
    fit_ood_detector, population_stability_index, score_ood,
)


def test_calibration_diagnostics_returns_documented_metrics():
    y = np.array([0, 1] * 100)
    p = np.where(y == 1, 0.7, 0.3)
    result = calibration_diagnostics(y, p)
    assert result["n"] == 200
    assert result["calibration_slope"] > 0
    assert 0 <= result["expected_calibration_error"] <= 1
    assert {"mean_predicted", "observed_rate", "absolute_gap"}.issubset(result["risk_deciles"])


def test_calibration_rejects_invalid_probability():
    with pytest.raises(ValueError):
        calibration_diagnostics([0, 1], [0.2, 1.2])


def test_fairness_reports_group_metrics_and_small_group_suppression():
    y = np.array([0, 1] * 40 + [0, 1] * 5)
    p = np.where(y == 1, 0.8, 0.2)
    groups = ["A"] * 80 + ["B"] * 10
    report = fairness_diagnostics(y, p, groups, min_group_size=20)
    a = report.loc[report.group == "A"].iloc[0]
    b = report.loc[report.group == "B"].iloc[0]
    assert a.status == "DESCRIPTIVE_ONLY"
    assert "fpr_ci95_low" in report.columns
    assert {"calibration_intercept", "calibration_slope", "calibration_ece"}.issubset(report.columns)
    assert b.status == "SUPPRESSED_SMALL_GROUP"


def test_psi_is_zero_for_identical_distributions():
    x = pd.Series(np.linspace(0, 1, 500))
    assert population_stability_index(x, x) == pytest.approx(0.0)


def test_drift_and_ood_reference_requirements():
    ref = pd.DataFrame({"x": np.random.default_rng(2).normal(size=200)})
    cur = pd.DataFrame({"x": np.random.default_rng(3).normal(1, size=200)})
    drift = drift_report(ref, cur)
    assert drift.loc[0, "status"] == "EVALUATED"
    detector = fit_ood_detector(ref)
    scored = score_ood(detector, cur)
    assert {"ood_score", "ood_flag"}.issubset(scored.columns)
    with pytest.raises(ValueError):
        fit_ood_detector(ref.iloc[:10])

def test_calibration_stability_is_reported_per_fold():
    y = np.array([0, 1] * 60)
    p = np.where(y == 1, 0.65, 0.35)
    folds = np.repeat([1, 2, 3], 40)
    result = calibration_by_fold(y, p, folds)
    assert len(result) == 3
    assert set(result.status) == {"EVALUATED"}
    assert {"calibration_intercept", "calibration_slope", "ece"}.issubset(result.columns)

def test_categorical_drift_is_evaluated():
    ref = pd.Series(["A", "B"] * 50)
    cur = pd.Series(["A"] * 80 + ["B"] * 20)
    from dashboard.reliability import categorical_stability_index
    assert categorical_stability_index(ref, cur) > 0

def test_feature_timing_gate_fails_closed_and_requires_exact_schema():
    audit = pd.DataFrame({
        "feature": ["A", "B"],
        "available_at_decision": ["VERIFIED_PRE_DECISION", "NOT_VERIFIED"],
        "evidence_reference": ["source://a", "source://b"],
        "reviewer": ["reviewer-a", "reviewer-b"],
        "review_date": ["2026-12-01", "2026-12-01"],
    })
    assert not feature_timing_gate(audit, ["A", "B"])
    audit["available_at_decision"] = "VERIFIED_PRE_DECISION"
    assert feature_timing_gate(audit, ["A", "B"])
    assert not feature_timing_gate(audit, ["A", "B", "C"])
    assert not feature_timing_gate(pd.concat([audit, audit.iloc[[0]]]), ["A", "B"])
    audit.loc[0, "evidence_reference"] = ""
    assert not feature_timing_gate(audit, ["A", "B"])
