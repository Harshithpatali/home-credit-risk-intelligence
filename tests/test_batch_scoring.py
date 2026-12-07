import numpy as np
import pandas as pd
import pytest

from dashboard.batch_scoring import (
    build_batch_results,
    relative_probability_groups,
    risk_categories,
)


def test_risk_categories_split_low_medium_high():
    result = risk_categories([0.05, 0.20, 0.49, 0.50, 0.95])
    assert result.tolist() == ["Low", "Medium", "Medium", "High", "High"]


def test_batch_results_include_id_probability_and_confidence_not_target_labels():
    inputs = pd.DataFrame({"SK_ID_CURR": [1001, 1002], "AMT_CREDIT": [10000, 20000]})
    result = build_batch_results(inputs, [0.10, 0.80])
    assert result["Customer ID"].tolist() == [1001, 1002]
    assert result["Predicted probability"].tolist() == pytest.approx([0.10, 0.80])
    assert result["Absolute probability band"].tolist() == ["Low", "High"]
    assert result["Confidence proxy (%)"].tolist() == pytest.approx([90.0, 80.0])
    assert result["_row_index"].tolist() == [0, 1]
    assert not any("TARGET" in column.upper() for column in result.columns)


def test_uploaded_target_is_not_repeated_as_a_prediction_label():
    inputs = pd.DataFrame({"SK_ID_CURR": [11, 12], "TARGET": [0, 1]})
    result = build_batch_results(inputs, [0.2, 0.7])
    assert "TARGET" not in " ".join(result.columns).upper()
    assert result["Predicted probability"].tolist() == pytest.approx([0.2, 0.7])


def test_batch_results_use_row_label_when_customer_id_is_missing():
    result = build_batch_results(pd.DataFrame({"x": [1, 2]}), [0.1, 0.9])
    assert result["Customer ID"].tolist() == ["Row 1", "Row 2"]


def test_relative_probability_groups_rank_applicants_within_the_uploaded_batch():
    result = relative_probability_groups(
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
    )
    assert result.tolist() == [
        "Lower third", "Lower third", "Lower third",
        "Middle third", "Middle third", "Middle third",
        "Upper third", "Upper third", "Upper third",
    ]


def test_relative_probability_groups_do_not_split_tied_probabilities():
    result = relative_probability_groups([0.05, 0.05, 0.05])
    assert result.tolist() == ["Middle third"] * 3


def test_batch_results_reject_mismatched_rows_and_invalid_probability():
    with pytest.raises(ValueError, match="row count"):
        build_batch_results(pd.DataFrame({"x": [1]}), [0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        risk_categories([np.nan])
    with pytest.raises(ValueError, match="between 0 and 1"):
        build_batch_results(pd.DataFrame({"x": [1]}), [1.2])
