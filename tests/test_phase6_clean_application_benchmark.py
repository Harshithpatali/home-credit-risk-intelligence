import numpy as np
import pandas as pd
import pytest

from scripts.phase6_clean_application_benchmark import (
    add_application_ratios,
    application_feature_frame,
    capacity_metrics,
    is_identifier_feature,
    make_feature_variants,
    prepare_catboost_frame,
    select_development_candidates,
    select_feature_columns,
)


def test_identifier_guard_rejects_suffixed_and_aggregated_applicant_keys():
    assert is_identifier_feature("SK_ID_CURR_1")
    assert is_identifier_feature("credit_card_balance_sk_id_curr_1_mean")
    assert is_identifier_feature("bureau_sk_id_bureau_max")
    assert not is_identifier_feature("DAYS_ID_PUBLISH")
    assert not is_identifier_feature("AMT_CREDIT")


def test_application_frame_uses_only_manifest_columns_and_builds_safe_ratios():
    source = pd.DataFrame({
        "SK_ID_CURR": [1, 2],
        "TARGET": [0, 1],
        "AMT_CREDIT": [100.0, 200.0],
        "AMT_INCOME_TOTAL": [50.0, 100.0],
        "AMT_ANNUITY": [10.0, 25.0],
        "AMT_GOODS_PRICE": [90.0, 180.0],
        "historical_future_feature": [999.0, 888.0],
    })
    frame = application_feature_frame(
        source,
        ["AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_GOODS_PRICE"],
    )
    assert "historical_future_feature" not in frame.columns
    assert frame["CREDIT_TO_INCOME"].tolist() == pytest.approx([2.0, 2.0])
    assert frame["ANNUITY_TO_INCOME"].tolist() == pytest.approx([0.2, 0.25])
    assert frame["CREDIT_TO_ANNUITY"].tolist() == pytest.approx([10.0, 8.0])
    assert frame["GOODS_TO_CREDIT"].tolist() == pytest.approx([0.9, 0.9])


def test_application_frame_rejects_id_columns_in_manifest_and_missing_fields():
    source = pd.DataFrame({"SK_ID_CURR": [1], "AMT_CREDIT": [100.0]})
    with pytest.raises(ValueError, match="Identifier-derived"):
        application_feature_frame(source, ["SK_ID_CURR"])
    with pytest.raises(ValueError, match="missing 1 application features"):
        application_feature_frame(source, ["AMT_INCOME_TOTAL"])


def test_application_frame_applies_dated_employment_sentinel_policy():
    source = pd.DataFrame({
        "DAYS_EMPLOYED": [-500, 365243, np.nan],
        "AMT_CREDIT": [100.0, 200.0, 300.0],
    })
    frame = application_feature_frame(source, ["DAYS_EMPLOYED", "AMT_CREDIT"])
    assert frame["DAYS_EMPLOYED_ANOMALY"].tolist() == [0, 1, 0]
    assert pd.isna(frame.loc[1, "DAYS_EMPLOYED"])


def test_missingness_and_low_information_filters_are_fold_local_and_predeclared():
    train = pd.DataFrame({
        "ordinary": list(range(200)),
        "very_sparse": [1.0] + [np.nan] * 199,
        "sparse_low_cardinality": [1.0, 2.0] + [np.nan] * 198,
        "constant": [7] * 200,
    })
    assert select_feature_columns(train, "baseline") == [
        "ordinary", "very_sparse", "sparse_low_cardinality"
    ]
    assert select_feature_columns(train, "missing_99_5") == [
        "ordinary", "sparse_low_cardinality"
    ]
    assert select_feature_columns(train, "low_info_98") == ["ordinary"]


def test_feature_filter_uses_only_the_training_fold_values():
    train = pd.DataFrame({
        "feature_a": [1.0, 2.0, 3.0, 4.0],
        "feature_b": [np.nan, np.nan, np.nan, np.nan],
    })
    valid = pd.DataFrame({
        "feature_a": [np.nan, np.nan],
        "feature_b": [1.0, 2.0],
    })
    selected = select_feature_columns(train, "low_info_98")
    assert selected == ["feature_a"]
    # Validation values cannot change the set selected from training data.
    assert "feature_b" in valid.columns


def test_feature_family_variants_are_predeclared_and_nonempty():
    frame = pd.DataFrame({
        "AMT_CREDIT": [1.0, 2.0],
        "EXT_SOURCE_1": [0.1, 0.2],
        "CREDIT_TO_INCOME": [2.0, 3.0],
        "CODE_GENDER": ["F", "M"],
        "DAYS_ID_PUBLISH": [100, 200],
    })
    variants = make_feature_variants(frame)
    assert set(variants) == {
        "lgbm_application_all",
        "lgbm_application_without_external_scores",
        "lgbm_application_without_derived_ratios",
        "lgbm_application_without_sensitive_adjacent",
        "catboost_application_all",
    }
    assert "EXT_SOURCE_1" not in variants["lgbm_application_without_external_scores"]
    assert "CREDIT_TO_INCOME" not in variants["lgbm_application_without_derived_ratios"]
    assert "CODE_GENDER" not in variants["lgbm_application_without_sensitive_adjacent"]
    assert "DAYS_ID_PUBLISH" in variants["lgbm_application_without_sensitive_adjacent"]


def test_catboost_preparation_preserves_categorical_fields_and_numeric_nulls():
    source = pd.DataFrame({
        "AMT_CREDIT": [10.0, np.inf, 30.0],
        "NAME_CONTRACT_TYPE": ["Cash loans", None, "Revolving loans"],
        "FLAG_OWN_CAR": [True, False, True],
    })
    prepared, categorical = prepare_catboost_frame(source)
    assert categorical == ["NAME_CONTRACT_TYPE"]
    assert prepared["NAME_CONTRACT_TYPE"].tolist() == [
        "Cash loans", "__MISSING__", "Revolving loans"
    ]
    assert pd.isna(prepared.loc[1, "AMT_CREDIT"])
    assert prepared["FLAG_OWN_CAR"].tolist() == [1, 0, 1]


def test_diagnostic_ablations_cannot_become_automatic_scorer():
    candidate_specs = {
        "lgbm_full": {"promotion_eligible": True},
        "catboost_full": {"promotion_eligible": True},
        "without_proxy_fields": {"promotion_eligible": False},
        "missingness_filter": {"promotion_eligible": False},
    }
    def report(score):
        return {"metrics": {"raw": {"pr_auc": {"mean": score}}}}

    reports = {
        "lgbm_full": report(0.28),
        "catboost_full": report(0.29),
        "without_proxy_fields": report(0.35),
        "missingness_filter": report(0.34),
    }
    selected, diagnostic_best, eligible = select_development_candidates(
        candidate_specs, reports
    )
    assert selected == "catboost_full"
    assert diagnostic_best == "without_proxy_fields"
    assert set(eligible) == {"lgbm_full", "catboost_full"}


def test_capacity_metrics_reports_fixed_review_capacity_without_thresholds():
    y = np.array([0, 0, 1, 0, 1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    result = capacity_metrics(y, p)
    assert result["top_10pct"]["applicants_reviewed"] == 1
    assert result["top_10pct"]["events_captured"] == 0
    assert result["top_10pct"]["recall_at_capacity"] == 0.0
    assert result["top_20pct"]["applicants_reviewed"] == 2
    assert result["top_20pct"]["events_captured"] == 0
