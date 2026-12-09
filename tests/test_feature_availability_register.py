import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_feature_availability_register_matches_active_phase6_schema():
    report = json.loads(
        (ROOT / "artifacts" / "phase6_clean_application_benchmark_report.json").read_text(
            encoding="utf-8"
        )
    )
    expected = report["candidates"]["lgbm_application_all"]["feature_columns_before_filter"]
    with (ROOT / "docs" / "FEATURE_AVAILABILITY_REGISTER.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    actual = [row["feature"] for row in rows]
    assert len(actual) == len(set(actual))
    assert set(actual) == set(expected)
    assert len(actual) == 125


def test_no_feature_is_marked_point_in_time_verified_without_evidence():
    with (ROOT / "docs" / "FEATURE_AVAILABILITY_REGISTER.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    assert rows
    assert all(row["decision_time_status"] == "NOT_VERIFIED" for row in rows)
    assert all(row["evidence_required"].strip() for row in rows)
