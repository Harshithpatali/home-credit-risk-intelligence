import numpy as np
import pandas as pd
import pytest

from scripts.phase4_nested_validation import (
    apply_platt, best_f1_threshold, fit_platt, require_external_manifest,
    risk_decile_bins, review_existing_subgroups, wilson_interval,
)


def test_platt_calibration_is_finite_and_monotone():
    y = np.array([0, 0, 0, 1, 1, 1] * 20)
    p = np.tile([0.05, 0.1, 0.2, 0.55, 0.7, 0.9], 20)
    params = fit_platt(y, p)
    calibrated = apply_platt(p, params)
    assert np.isfinite(calibrated).all()
    assert ((calibrated > 0) & (calibrated < 1)).all()
    assert np.all(np.diff(calibrated[:6]) > 0)


def test_threshold_is_bounded_and_uses_supplied_data():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.6, 0.8, 0.9])
    threshold, value = best_f1_threshold(y, p)
    assert 0 <= threshold <= 1
    assert value > 0.8


def test_wilson_interval_contains_observed_rate():
    low, high = wilson_interval(8, 100)
    assert low <= 0.08 <= high


def test_risk_decile_table_has_wilson_intervals():
    y = np.array([0, 1] * 50)
    p = np.linspace(0.01, 0.99, 100)
    result = risk_decile_bins(y, p, repeat=1)
    assert result["n"].sum() == 100
    assert result["events"].sum() == 50
    assert (result.observed_rate_ci95_low <= result.observed_positive_rate).all()
    assert (result.observed_rate_ci95_high >= result.observed_positive_rate).all()


def test_existing_subgroup_review_keeps_and_ranks_all_rows():
    n = 76
    frame = pd.DataFrame({
        "feature": ["CODE_GENDER"] * n,
        "group": [str(i) for i in range(n)],
        "n": [1000] * n,
        "small_sample_caution": [False] * n,
        "mean_prediction_minus_observed_rate": np.linspace(-0.02, 0.02, n),
        "false_negative_rate_at_cross_fitted_threshold": np.linspace(0.1, 0.8, n),
        "false_positive_rate_at_cross_fitted_threshold": np.linspace(0.01, 0.2, n),
        "brier": np.linspace(0.04, 0.1, n),
        "recall_at_cross_fitted_threshold": np.linspace(0.9, 0.2, n),
        "precision_at_cross_fitted_threshold": np.linspace(0.4, 0.1, n),
    })
    reviewed = review_existing_subgroups(frame)
    assert len(reviewed) == 76
    assert reviewed.screening_priority_count.max() >= 1


def test_external_manifest_requires_maturity_and_compatibility():
    manifest = {
        "source_name": "External cohort",
        "source_documentation_uri": "https://example.org/data",
        "license_or_access_basis": "approved research license",
        "cohort_start_date": "2027-01-01",
        "cohort_end_date": "2027-12-31",
        "target_name": "TARGET",
        "target_definition": "matching Home Credit payment-difficulties definition",
        "target_observation_window": "matching original observation window",
        "target_maturity_confirmed": True,
        "features_available_at_application": True,
        "feature_pipeline_version": "same frozen pipeline",
        "independent_of_home_credit_train": True,
        "reviewed_for_target_compatibility": True,
        # Evidence references are required even in unit fixtures. The evaluator
        # separately verifies the bundle contents and artifact checksums.
        "evidence_bundle_r2_key": "external/evidence/test-bundle.json",
        "reviewer": "Test reviewer",
        "reviewed_at_utc": "2026-12-04T00:00:00Z",
        "feature_schema_sha256": "a" * 64,
        "point_in_time_audit_status": "passed",
    }
    require_external_manifest(manifest)
    invalid = {**manifest, "target_maturity_confirmed": False}
    with pytest.raises(ValueError, match="target_maturity_confirmed"):
        require_external_manifest(invalid)



def test_nested_threshold_cv_evaluates_outer_folds_with_inner_only_thresholds():
    from sklearn.linear_model import LogisticRegression
    from scripts.phase4_nested_validation import nested_threshold_cv

    rng = np.random.default_rng(42)
    n = 180
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logits = -2.2 + 0.9 * x1 - 0.3 * x2
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probabilities).astype("int8")
    # Keep both classes plentiful in the small nested-CV fixture.
    y[:30] = np.tile([0, 1], 15)
    frame = pd.DataFrame({"x1": x1, "x2": x2})
    factory_seeds = []
    def factory(train_frame, seed):
        factory_seeds.append(seed)
        return LogisticRegression(max_iter=200, random_state=seed)

    repeats, folds, thresholds = nested_threshold_cv(
        frame, pd.Series(y), factory, outer_seeds=(11,), outer_splits=3, inner_splits=3
    )
    assert len(repeats) == 1
    assert np.isfinite(repeats[0]["raw_oof"]).all()
    assert np.isfinite(repeats[0]["calibrated_oof"]).all()
    assert len(folds) == 3
    assert len(thresholds) == 3
    assert len(factory_seeds) == 3 * 3 * 3
    assert len(set(factory_seeds)) == 3 * 3 * 3
    assert folds["outer_validation_ensemble_member_count"].eq(9).all()
    assert (folds["outer_validation_n"] > 0).all()
    assert (thresholds["threshold"].between(0, 1)).all()



def test_existing_subgroup_review_retains_undefined_error_rates():
    frame = pd.DataFrame({
        "feature": ["CODE_GENDER", "CODE_GENDER"],
        "group": ["single_class", "large_group"],
        "n": [12, 1000],
        "small_sample_caution": [True, False],
        "mean_prediction_minus_observed_rate": [0.01, 0.02],
        "false_negative_rate_at_cross_fitted_threshold": [np.nan, 0.4],
        "false_positive_rate_at_cross_fitted_threshold": [np.nan, 0.2],
        "brier": [0.04, 0.07],
        "recall_at_cross_fitted_threshold": [0.0, 0.6],
        "precision_at_cross_fitted_threshold": [0.0, 0.3],
    })
    reviewed = review_existing_subgroups(frame)
    assert len(reviewed) == 2
    rare = reviewed.loc[reviewed["group"] == "single_class"].iloc[0]
    assert rare["false_negative_rate_rank"] > 0
    assert rare["false_positive_rate_rank"] > 0
    assert pd.isna(rare["false_negative_rate_at_cross_fitted_threshold"])
    assert "Small group" in rare["screening_note"]


def test_json_safe_records_turn_missing_values_into_null():
    from scripts.phase4_nested_validation import json_safe_records
    frame = pd.DataFrame({"defined": [0.2], "undefined": [np.nan]})
    rows = json_safe_records(frame)
    assert rows == [{"defined": 0.2, "undefined": None}]



def test_nested_repeat_summary_uses_per_row_fold_threshold_predictions():
    from scripts.phase4_nested_validation import binary_metrics_from_predictions

    y = np.array([0, 0, 1, 1, 0, 1])
    pred = np.array([False, True, True, False, False, True])
    result = binary_metrics_from_predictions(y, pred)
    assert result["tp"] == 2
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 2
    assert result["f1"] == 2 / 3

def test_subgroup_error_rate_ratios_use_matching_nested_predictions():
    from scripts.phase4_nested_validation import add_global_error_rate_ratios

    y = np.array([0, 0, 1, 1, 0, 1])
    nested_predictions = np.array([True, False, True, False, False, True])
    subgroup_frame = pd.DataFrame({
        "feature": ["CODE_GENDER"],
        "group": ["A"],
        "false_positive_rate": [1.0],
        "false_negative_rate": [0.0],
    })

    reviewed, overall = add_global_error_rate_ratios(
        subgroup_frame, y, nested_predictions
    )

    assert overall["false_positive_rate"] == pytest.approx(1 / 3)
    assert overall["false_negative_rate"] == pytest.approx(1 / 3)
    assert reviewed.loc[0, "fpr_ratio_to_global"] == pytest.approx(3.0)
    assert reviewed.loc[0, "fnr_ratio_to_global"] == pytest.approx(0.0)



def test_frozen_development_ensemble_averages_member_probabilities():
    from scripts.phase4_nested_validation import predict_development_ensemble

    class ConstantModel:
        def __init__(self, probability):
            self.probability = probability

        def predict_proba(self, frame):
            positive = np.full(len(frame), self.probability)
            return np.column_stack([1.0 - positive, positive])

    frame = pd.DataFrame({"x": [1, 2, 3]})
    ensemble = [
        [ConstantModel(0.1), ConstantModel(0.3)],
        [ConstantModel(0.5), ConstantModel(0.7)],
    ]
    scores = predict_development_ensemble(ensemble, frame)
    assert scores == pytest.approx([0.4, 0.4, 0.4])


def test_frozen_development_ensemble_contains_three_repeats_of_three_fold_members():
    from scripts.phase4_nested_validation import fit_development_ensemble

    class FitOnlyModel:
        def fit(self, frame, target):
            self.n_rows = len(frame)
            return self

    x = pd.DataFrame({"x": np.arange(90)})
    y = pd.Series(np.tile([0, 1], 45), dtype="int8")
    seeds_seen = []

    def factory(train_frame, seed):
        seeds_seen.append(seed)
        return FitOnlyModel()

    ensemble = fit_development_ensemble(
        x, y, factory, seeds=(20261210, 20261211, 20261212), inner_splits=3
    )
    assert [len(members) for members in ensemble] == [3, 3, 3]
    assert len(seeds_seen) == 9
    assert len(set(seeds_seen)) == 9


def test_frozen_development_ensemble_rejects_empty_members():
    from scripts.phase4_nested_validation import predict_development_ensemble

    with pytest.raises(ValueError, match="at least one model"):
        predict_development_ensemble([], pd.DataFrame({"x": [1]}))


def test_phase4_consumes_latest_phase3_publication():
    from scripts.phase4_nested_validation import PHASE3_PREFIX
    assert PHASE3_PREFIX == "phase3/validation/latest"


def test_frozen_phase4_baseline_cannot_be_overwritten_without_explicit_authorization():
    from scripts.phase4_nested_validation import assert_frozen_baseline_is_protected

    class ExistingBaseline:
        def list_objects_v2(self, **kwargs):
            return {"Contents": [
                {"Key": "phase4/frozen/latest/frozen_lightgbm_scorer.joblib"},
                {"Key": "phase4/frozen/latest/frozen_model_manifest.json"},
            ]}

    with pytest.raises(RuntimeError, match="already frozen"):
        assert_frozen_baseline_is_protected(ExistingBaseline(), allow_refreeze=False)

    existing = assert_frozen_baseline_is_protected(
        ExistingBaseline(), allow_refreeze=True
    )
    assert len(existing) == 2


def test_initial_phase4_freeze_is_allowed_when_no_baseline_exists():
    from scripts.phase4_nested_validation import assert_frozen_baseline_is_protected

    class EmptyBucket:
        def list_objects_v2(self, **kwargs):
            return {"Contents": []}

    assert assert_frozen_baseline_is_protected(EmptyBucket()) == []
