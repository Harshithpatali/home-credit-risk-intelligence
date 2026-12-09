import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_feature_availability_audit_covers_active_schema_and_fails_closed():
    path = ROOT / "docs" / "feature_availability_audit.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    report = __import__("json").loads((ROOT / "artifacts" / "phase6_clean_application_benchmark_report.json").read_text())
    expected = report["candidates"]["lgbm_application_all"]["feature_columns_before_filter"]
    assert len(rows) == 125
    assert [row["feature"] for row in rows] == expected
    assert all(row["available_at_decision"] == "NOT_VERIFIED" for row in rows)
    assert all(row["evidence_required"] for row in rows)
