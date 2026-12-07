from io import StringIO

import numpy as np
import pandas as pd
import pytest

from dashboard.batch_scoring import (
    build_batch_results,
    export_batch_results,
    relative_probability_groups,
    risk_categories,
)
from dashboard.inference import (
    add_application_semantic_features,
    find_identifier_derived_features,
    prepare_catboost_input,
    prepare_features,
    predict_probabilities,
)


def test_absolute_probability_bands_respect_documented_boundaries():
    result = risk_categories([0.05, 0.20, 0.49, 0.50, 0.95])
    assert result.tolist() == ["Low", "Medium", "Medium", "High", "High"]


def test_relative_probability_groups_rank_applicants_within_the_batch():
    result = relative_probability_groups(
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
    )
    assert result.tolist() == [
        "Lower third", "Lower third", "Lower third",
        "Middle third", "Middle third", "Middle third",
        "Upper third", "Upper third", "Upper third",
    ]


def test_relative_groups_handle_ties_without_splitting_them():
    result = relative_probability_groups([0.05, 0.05, 0.05])
    assert result.tolist() == ["Middle third"] * 3


def test_relative_groups_cover_27_and_30_distinct_applicants_evenly():
    groups_27 = relative_probability_groups(np.linspace(0.01, 0.27, 27))
    groups_30 = relative_probability_groups(np.linspace(0.01, 0.30, 30))
    assert pd.Series(groups_27).value_counts().to_dict() == {
        "Lower third": 9, "Middle third": 9, "Upper third": 9
    }
    assert pd.Series(groups_30).value_counts().to_dict() == {
        "Lower third": 10, "Middle third": 10, "Upper third": 10
    }


def test_single_applicant_has_neutral_relative_group():
    assert relative_probability_groups([0.12]).tolist() == ["Middle third"]


def test_batch_results_preserve_ids_and_probabilities_without_confidence_claims():
    inputs = pd.DataFrame({"SK_ID_CURR": [1001, 1002], "AMT_CREDIT": [10000, 20000]})
    result = build_batch_results(inputs, [0.10, 0.80])
    assert result["Customer ID"].tolist() == [1001, 1002]
    assert result["Predicted probability"].tolist() == pytest.approx([0.10, 0.80])
    assert result["Absolute probability band"].tolist() == ["Low", "High"]
    assert result["Relative probability group"].tolist() == ["Lower third", "Upper third"]
    assert result["_row_index"].tolist() == [0, 1]
    assert not any("TARGET" in column.upper() for column in result.columns)
    assert not any("CONFIDENCE" in column.upper() for column in result.columns)


def test_batch_results_do_not_expose_uploaded_target_labels():
    result = build_batch_results(
        pd.DataFrame({"SK_ID_CURR": [11, 12], "TARGET": [0, 1]}), [0.2, 0.7]
    )
    assert "TARGET" not in " ".join(result.columns).upper()


def test_missing_customer_id_uses_explicit_row_identifiers():
    result = build_batch_results(pd.DataFrame({"x": [1, 2]}), [0.1, 0.9])
    assert result["Customer ID"].tolist() == ["Row 1", "Row 2"]


def test_customer_ids_must_be_present_and_unique_when_supplied():
    with pytest.raises(ValueError, match="missing customer identifiers"):
        build_batch_results(pd.DataFrame({"SK_ID_CURR": [1, None]}), [0.1, 0.2])
    with pytest.raises(ValueError, match="duplicate customer identifiers"):
        build_batch_results(pd.DataFrame({"SK_ID_CURR": [1, 1]}), [0.1, 0.2])


def test_complete_export_contains_every_applicant_sorted_highest_first():
    inputs = pd.DataFrame({"SK_ID_CURR": list(range(30))})
    probabilities = np.linspace(0.01, 0.30, 30)
    results = build_batch_results(inputs, probabilities)
    exported = export_batch_results(results)
    assert len(exported) == len(inputs) == 30
    assert exported["Customer ID"].tolist() == list(range(29, -1, -1))
    assert exported["Predicted probability"].dtype.kind == "f"
    assert exported["Predicted probability"].tolist() == pytest.approx(
        sorted(probabilities, reverse=True)
    )
    assert "_row_index" not in exported.columns

    # CSV round-trip must retain all rows and numeric probabilities.
    round_trip = pd.read_csv(StringIO(exported.to_csv(index=False, float_format="%.10g")))
    assert round_trip.shape == (30, 4)
    assert round_trip["Customer ID"].tolist() == list(range(29, -1, -1))
    assert round_trip["Predicted probability"].dtype.kind == "f"


def test_complete_export_rejects_a_filtered_probability_group():
    inputs = pd.DataFrame({"SK_ID_CURR": list(range(30))})
    probabilities = np.linspace(0.01, 0.30, 30)
    results = build_batch_results(inputs, probabilities)
    low_only = results.loc[results["Absolute probability band"] == "Low"].copy()

    with pytest.raises(ValueError, match="of 30 applicants"):
        export_batch_results(low_only, expected_rows=len(inputs))


def test_complete_export_rejects_non_contiguous_source_row_references():
    inputs = pd.DataFrame({"SK_ID_CURR": list(range(5))})
    results = build_batch_results(inputs, [0.01, 0.02, 0.03, 0.25, 0.60])
    incomplete = results.drop(index=2)

    with pytest.raises(ValueError, match="filtered or incomplete"):
        export_batch_results(incomplete, expected_rows=len(inputs))


def test_published_30_row_sample_has_complete_consistent_predictions():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    applicants = pd.read_csv(root / "data" / "home_credit_batch_scoring_30.csv")
    predictions = pd.read_csv(root / "data" / "home_credit_batch_predictions_30.csv")

    assert applicants.shape == (30, 461)
    assert predictions.shape == (30, 4)
    assert predictions.columns.tolist() == [
        "Customer ID",
        "Predicted probability",
        "Absolute probability band",
        "Relative probability group",
    ]
    assert applicants["SK_ID_CURR"].notna().all()
    assert applicants["SK_ID_CURR"].astype(str).is_unique
    assert predictions["Customer ID"].astype(str).is_unique
    assert set(predictions["Customer ID"].astype(str)) == set(
        applicants["SK_ID_CURR"].astype(str)
    )
    assert predictions["Predicted probability"].between(0, 1).all()
    assert predictions["Predicted probability"].is_monotonic_decreasing
    assert predictions["Absolute probability band"].tolist() == risk_categories(
        predictions["Predicted probability"].to_numpy()
    ).tolist()
    assert predictions["Relative probability group"].tolist() == relative_probability_groups(
        predictions["Predicted probability"].to_numpy()
    ).tolist()


def test_build_batch_results_rejects_mismatched_rows_and_invalid_probabilities():
    with pytest.raises(ValueError, match="row count"):
        build_batch_results(pd.DataFrame({"x": [1]}), [0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        risk_categories([np.nan])
    with pytest.raises(ValueError, match="between 0 and 1"):
        build_batch_results(pd.DataFrame({"x": [1]}), [1.2])
    with pytest.raises(ValueError, match="one-dimensional"):
        risk_categories([[0.1, 0.2]])
    with pytest.raises(ValueError, match="cutoffs"):
        risk_categories([0.1], 0.5, 0.2)


def test_inference_blocks_identifier_derived_bundle_columns():
    bad = find_identifier_derived_features([
        "AMT_CREDIT",
        "SK_ID_CURR_1",
        "credit_card_balance_sk_id_curr_1_mean",
        "DAYS_ID_PUBLISH",
    ])
    assert bad == ["SK_ID_CURR_1", "credit_card_balance_sk_id_curr_1_mean"]


def test_prepare_features_refuses_identifier_contaminated_bundle():
    bundle = {
        "feature_columns": ["AMT_CREDIT", "credit_card_balance_sk_id_curr_1_mean"],
        "ratio_features": [],
    }
    with pytest.raises(ValueError, match="identifier-derived inputs"):
        prepare_features(pd.DataFrame({"AMT_CREDIT": [100.0]}), bundle)


def test_catboost_inference_preprocessing_matches_training_category_policy():
    frame = pd.DataFrame({
        "AMT_CREDIT": [100.0, np.inf],
        "NAME_CONTRACT_TYPE": ["Cash loans", None],
        "FLAG_OWN_CAR": [True, False],
    })
    prepared = prepare_catboost_input(frame, ["NAME_CONTRACT_TYPE"])
    assert prepared["NAME_CONTRACT_TYPE"].tolist() == ["Cash loans", "__MISSING__"]
    assert pd.isna(prepared.loc[1, "AMT_CREDIT"])
    assert prepared["FLAG_OWN_CAR"].tolist() == [1, 0]


def test_days_employed_sentinel_creates_flag_and_missing_model_value():
    source = pd.DataFrame({
        "DAYS_EMPLOYED": [-1200, 365243, np.nan, -50],
    })
    result = add_application_semantic_features(source)
    assert result["DAYS_EMPLOYED_ANOMALY"].tolist() == [0, 1, 0, 0]
    assert result["DAYS_EMPLOYED"].iloc[[0, 3]].tolist() == [-1200.0, -50.0]
    assert pd.isna(result["DAYS_EMPLOYED"].iloc[1])
    assert pd.isna(result["DAYS_EMPLOYED"].iloc[2])
    # The derived transform must be idempotent for CSVs that already carry the flag.
    repeated = add_application_semantic_features(result)
    pd.testing.assert_frame_equal(result, repeated)


def test_days_employed_sentinel_flag_rejects_contradictory_input():
    source = pd.DataFrame({
        "DAYS_EMPLOYED": [365243, -200],
        "DAYS_EMPLOYED_ANOMALY": [0, 1],
    })
    with pytest.raises(ValueError, match="conflicts with DAYS_EMPLOYED"):
        add_application_semantic_features(source)


def test_prepare_features_recomputes_ratios_drops_metadata_and_keeps_nulls():
    source = pd.DataFrame({
        "SK_ID_CURR": [100, 101],
        "TARGET": [0, 1],
        "AMT_CREDIT": [100.0, 200.0],
        "AMT_INCOME_TOTAL": [50.0, 100.0],
        "OTHER": [3.0, np.nan],
        "CREDIT_TO_INCOME": [999.0, 999.0],
    })
    bundle = {
        "feature_columns": ["AMT_CREDIT", "AMT_INCOME_TOTAL", "OTHER", "CREDIT_TO_INCOME"],
        "ratio_features": ["CREDIT_TO_INCOME"],
    }
    features, missing = prepare_features(source, bundle)
    assert list(features.columns) == bundle["feature_columns"]
    assert features["CREDIT_TO_INCOME"].tolist() == pytest.approx([2.0, 2.0])
    assert features["OTHER"].isna().tolist() == [False, True]
    assert missing == []


def test_prepare_features_rejects_incomplete_or_unexpected_schema():
    bundle = {"feature_columns": ["A", "B"], "ratio_features": []}
    with pytest.raises(ValueError, match="missing 1 of 2 required"):
        prepare_features(pd.DataFrame({"A": [1]}), bundle)
    with pytest.raises(ValueError, match="Unexpected input columns"):
        prepare_features(pd.DataFrame({"A": [1], "B": [2], "C": [3]}), bundle)


def test_prepare_features_allows_single_applicant_missing_keys_only_when_requested():
    bundle = {"feature_columns": ["A", "B"], "ratio_features": []}
    with pytest.raises(ValueError, match="missing 1 of 2 required"):
        prepare_features(pd.DataFrame({"A": [1]}), bundle)
    features, missing = prepare_features(
        pd.DataFrame({"A": [1]}), bundle, allow_missing_columns=True
    )
    assert missing == ["B"]
    assert features["B"].isna().all()


def test_prepare_features_rejects_applicant_rows_with_no_usable_values():
    bundle = {"feature_columns": ["A", "B"], "ratio_features": []}
    with pytest.raises(ValueError, match="no usable feature values"):
        prepare_features(pd.DataFrame({"A": [np.nan], "B": [np.nan]}), bundle)


class DummyModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.tile([0.8, 0.2], (len(frame), 1))


class ReversedClassModel:
    classes_ = np.array([1, 0])

    def predict_proba(self, frame):
        return np.tile([0.2, 0.8], (len(frame), 1))


class IdentityCalibrator:
    def predict_proba(self, logits):
        positive = 1 / (1 + np.exp(-logits[:, 0]))
        return np.column_stack([1 - positive, positive])


def test_predict_probabilities_selects_class_one_not_assumed_column_order():
    frame = pd.DataFrame({"x": [1, 2]})
    result = predict_probabilities({"model": ReversedClassModel()}, frame)
    assert result.tolist() == pytest.approx([0.2, 0.2])


def test_predict_probabilities_applies_declared_sigmoid_calibrator():
    frame = pd.DataFrame({"x": [1, 2]})
    result = predict_probabilities({
        "model": DummyModel(),
        "calibration_method": "sigmoid",
        "calibrator": IdentityCalibrator(),
    }, frame)
    assert result.tolist() == pytest.approx([0.2, 0.2])


def test_predict_probabilities_rejects_missing_calibrator_and_invalid_output():
    frame = pd.DataFrame({"x": [1]})
    with pytest.raises(ValueError, match="calibrator is missing"):
        predict_probabilities({
            "model": DummyModel(), "calibration_method": "sigmoid"
        }, frame)
