import numpy as np
import pandas as pd
import pytest

from scripts.phase5_decision_policy import (
    build_subgroup_watchlist,
    evaluate_capacity_scenarios,
    summarize_capacity_scenarios,
    validate_run_id,
)


def make_deciles(repeat=1):
    events = [8, 7, 6, 5, 4, 3, 2, 1, 1, 0]
    return pd.DataFrame({
        "repeat": [repeat] * 10,
        "risk_decile": list(range(1, 11)),
        "n": [10] * 10,
        "events": events,
        "mean_predicted_probability": np.linspace(0.35, 0.02, 10),
        "observed_positive_rate": np.array(events) / 10,
    })


def test_capacity_scenarios_use_highest_risk_deciles_and_preserve_counts():
    result = evaluate_capacity_scenarios(make_deciles(), (10, 20, 50))
    top10 = result.loc[result.review_capacity_pct == 10].iloc[0]
    top20 = result.loc[result.review_capacity_pct == 20].iloc[0]
    top50 = result.loc[result.review_capacity_pct == 50].iloc[0]

    assert top10.reviewed_applicants == 10
    assert top10.events_captured == 8
    assert top10.events_missed == 29
    assert top10.precision_review_yield == pytest.approx(0.8)
    assert top10.event_recall_capture == pytest.approx(8 / 37)
    assert top20.events_captured == 15
    assert top20.precision_review_yield == pytest.approx(15 / 20)
    assert top50.events_captured == 30
    assert top50.reviewed_applicants == 50
    assert top50.events_missed + top50.events_captured == 37


def test_capacity_scenarios_are_computed_separately_per_repeat():
    frame = pd.concat([make_deciles(1), make_deciles(2)], ignore_index=True)
    frame.loc[(frame.repeat == 2) & (frame.risk_decile == 1), "events"] = 5
    result = evaluate_capacity_scenarios(frame, (10,))
    assert result.repeat.tolist() == [1, 2]
    assert result.events_captured.tolist() == [8, 5]
    summary = summarize_capacity_scenarios(result)
    assert summary.loc[0, "repeat_count"] == 2
    assert summary.loc[0, "event_capture_pct_mean"] == pytest.approx(
        ((8 / 37) + (5 / 34)) * 50
    )


def test_capacity_requires_decile_boundary_resolution():
    with pytest.raises(ValueError, match="10-point increments"):
        evaluate_capacity_scenarios(make_deciles(), (5,))
    with pytest.raises(ValueError, match="10-point increments"):
        evaluate_capacity_scenarios(make_deciles(), (15,))


def test_capacity_rejects_missing_or_duplicate_deciles():
    missing = make_deciles().iloc[:-1].copy()
    with pytest.raises(ValueError, match="exactly one row"):
        evaluate_capacity_scenarios(missing, (10,))
    duplicate = pd.concat([make_deciles(), make_deciles().iloc[[0]]])
    with pytest.raises(ValueError, match="exactly one row"):
        evaluate_capacity_scenarios(duplicate, (10,))


def test_capacity_rejects_invalid_event_counts():
    frame = make_deciles()
    frame.loc[0, "events"] = 11
    with pytest.raises(ValueError, match="between zero and decile row counts"):
        evaluate_capacity_scenarios(frame, (10,))


def test_capacity_rejects_incorrect_risk_order():
    frame = make_deciles()
    frame.loc[0, "mean_predicted_probability"] = 0.001
    with pytest.raises(ValueError, match="not ordered high-to-low risk"):
        evaluate_capacity_scenarios(frame, (10,))


def test_subgroup_watchlist_keeps_descriptive_flags_and_small_sample_caution():
    frame = pd.DataFrame({
        "feature": ["ORGANIZATION_TYPE", "CODE_GENDER", "REGION"],
        "group": ["A", "B", "C"],
        "n": [1000, 120, 800],
        "absolute_calibration_gap": [0.02, 0.003, 0.004],
        "fpr_ratio_to_global": [1.1, 2.3, 1.2],
        "fnr_ratio_to_global": [1.2, 1.1, 1.0],
        "large_calibration_gap_flag": [True, False, False],
        "elevated_error_rate_flag": [False, True, False],
    })
    watchlist, summary = build_subgroup_watchlist(frame)
    assert len(watchlist) == 2
    assert summary["groups_evaluated"] == 3
    assert summary["groups_n_at_least_500"] == 2
    assert summary["large_calibration_gap_flags"] == 1
    assert summary["elevated_error_rate_flags"] == 1
    assert watchlist.loc[watchlist.group == "B", "small_sample_caution"].iloc[0]


def test_subgroup_watchlist_retains_undefined_rate_fields():
    frame = pd.DataFrame({
        "feature": ["CODE_GENDER"],
        "group": ["small_single_class"],
        "n": [10],
        "absolute_calibration_gap": [0.01],
        "fpr_ratio_to_global": [np.nan],
        "fnr_ratio_to_global": [np.nan],
        "large_calibration_gap_flag": [False],
        "elevated_error_rate_flag": [False],
    })
    watchlist, summary = build_subgroup_watchlist(frame)
    assert watchlist.empty
    assert summary["groups_evaluated"] == 1


def test_phase4_run_id_is_validated():
    assert validate_run_id("20261204T022712Z") == "20261204T022712Z"
    with pytest.raises(ValueError):
        validate_run_id("../../latest")
