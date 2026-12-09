"""Fail-closed validation for the Phase 6 point-in-time feature evidence register."""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "docs" / "feature_availability_audit.csv"
ALLOWED_STATUSES = {"NOT_VERIFIED", "VERIFIED_PRE_DECISION", "EXCLUDED"}


def validate_register(path: Path = REGISTER) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Feature availability register is empty.")
    required = {
        "feature", "source", "available_at_decision", "evidence_required",
        "evidence_reference", "reviewer", "review_date", "proxy_risk_flag",
    }
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"Feature register is missing columns: {sorted(missing_columns)}")
    features = [row["feature"].strip() for row in rows]
    if any(not feature for feature in features):
        raise ValueError("Feature register contains a blank feature name.")
    duplicates = sorted(name for name, count in Counter(features).items() if count > 1)
    if duplicates:
        raise ValueError(f"Feature register contains duplicate features: {duplicates}")
    invalid = sorted({row["available_at_decision"] for row in rows} - ALLOWED_STATUSES)
    if invalid:
        raise ValueError(f"Feature register contains invalid statuses: {invalid}")

    evidence_errors = []
    for row in rows:
        status = row["available_at_decision"]
        if status == "NOT_VERIFIED":
            continue
        missing = [
            field for field in ("evidence_reference", "reviewer", "review_date")
            if not row.get(field, "").strip()
        ]
        if missing:
            evidence_errors.append({
                "feature": row["feature"], "missing_fields": missing,
            })
            continue
        try:
            date.fromisoformat(row["review_date"].strip())
        except ValueError:
            evidence_errors.append({
                "feature": row["feature"], "missing_fields": ["review_date must be YYYY-MM-DD"],
            })
    if evidence_errors:
        raise ValueError(f"Reviewed feature rows lack traceable evidence: {evidence_errors[:10]}")

    counts = Counter(row["available_at_decision"] for row in rows)
    verified = counts["VERIFIED_PRE_DECISION"]
    excluded = counts["EXCLUDED"]
    unverified = counts["NOT_VERIFIED"]
    release_ready = len(rows) > 0 and verified == len(rows)
    return {
        "feature_count": len(rows),
        "verified_pre_decision": verified,
        "excluded": excluded,
        "not_verified": unverified,
        "release_ready": release_ready,
        "release_decision": "ELIGIBLE_FOR_SEPARATE_REVIEW" if release_ready else "BLOCKED",
        "rule": "Every active feature must be VERIFIED_PRE_DECISION with evidence, reviewer and ISO review date.",
    }


def main() -> None:
    report = validate_register()
    print("FEATURE_GOVERNANCE_AUDIT", json.dumps(report, sort_keys=True))
    if not report["release_ready"]:
        print("FEATURE_GOVERNANCE_BLOCKED: no point-in-time approval is implied.")


if __name__ == "__main__":
    main()
