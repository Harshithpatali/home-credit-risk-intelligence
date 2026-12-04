"""Capacity-constrained review research from frozen Phase 4 nested OOF artifacts.

This script never loads, fits, recalibrates, or modifies the LightGBM scorer.
It evaluates top-k review queues at the saved nested-OOF risk-decile boundaries.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import phase2_lightgbm_diagnostics as phase2
except ImportError:
    import phase2_lightgbm_diagnostics as phase2

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
PHASE4_RUN_ID = os.getenv("PHASE4_RUN_ID", "")
DEFAULT_CAPACITIES = (10, 20, 30, 50)


def validate_run_id(value: str) -> str:
    if not re.fullmatch(r"\d{8}T\d{6}Z", value or ""):
        raise ValueError("PHASE4_RUN_ID must use the UTC form YYYYMMDDTHHMMSSZ.")
    return value


def evaluate_capacity_scenarios(
    deciles: pd.DataFrame,
    capacities=(10, 20, 30, 50),
) -> pd.DataFrame:
    """Calculate top-risk-decile review outcomes independently for each repeat.

    Capacity is a percentage of applicants prioritized for manual review.
    Only 10-percentage-point boundaries can be evaluated because Phase 4
    persisted decile aggregates rather than row-level OOF probabilities.
    """
    required = {
        "repeat", "risk_decile", "n", "events",
        "mean_predicted_probability", "observed_positive_rate",
    }
    missing = sorted(required - set(deciles.columns))
    if missing:
        raise ValueError(f"Nested risk-decile artifact is missing columns: {missing}")
    if deciles.empty:
        raise ValueError("Nested risk-decile artifact is empty.")

    capacities = tuple(capacities)
    if not capacities:
        raise ValueError("At least one review capacity is required.")
    for capacity in capacities:
        if (
            isinstance(capacity, bool)
            or not isinstance(capacity, (int, np.integer))
            or capacity < 10
            or capacity > 100
            or capacity % 10 != 0
        ):
            raise ValueError(
                "Capacities must be integer percentages from 10 to 100 "
                "in 10-point increments; finer cutoffs require row-level OOF scores."
            )

    frame = deciles.copy()
    for column in ("repeat", "risk_decile", "n", "events"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    frame["mean_predicted_probability"] = pd.to_numeric(
        frame["mean_predicted_probability"], errors="raise"
    )
    frame["observed_positive_rate"] = pd.to_numeric(
        frame["observed_positive_rate"], errors="raise"
    )

    if (frame["n"] <= 0).any():
        raise ValueError("Every decile must contain at least one row.")
    if ((frame["events"] < 0) | (frame["events"] > frame["n"])).any():
        raise ValueError("Event counts must be between zero and decile row counts.")
    if (
        ~np.isfinite(frame["mean_predicted_probability"]).all()
        or ~np.isfinite(frame["observed_positive_rate"]).all()
    ):
        raise ValueError("Decile probabilities and observed rates must be finite.")
    if (
        (frame["mean_predicted_probability"] < 0).any()
        or (frame["mean_predicted_probability"] > 1).any()
        or (frame["observed_positive_rate"] < 0).any()
        or (frame["observed_positive_rate"] > 1).any()
    ):
        raise ValueError("Probabilities and event rates must be between zero and one.")

    rows = []
    for repeat, group in frame.groupby("repeat", sort=True):
        group = group.sort_values("risk_decile").reset_index(drop=True)
        if group["risk_decile"].tolist() != list(range(1, 11)):
            raise ValueError(
                f"Repeat {repeat} must contain exactly one row for each risk decile 1–10."
            )
        if group["n"].max() - group["n"].min() > 1:
            raise ValueError(f"Repeat {repeat} has inconsistent decile sizes.")
        if (group["mean_predicted_probability"].diff().dropna() > 1e-8).any():
            raise ValueError(
                f"Repeat {repeat} is not ordered high-to-low risk from decile 1 to 10."
            )

        total_n = int(group["n"].sum())
        total_events = int(group["events"].sum())
        total_non_events = total_n - total_events
        prevalence = total_events / total_n
        for capacity in capacities:
            n_deciles = capacity // 10
            selected = group[group["risk_decile"] <= n_deciles]
            reviewed_n = int(selected["n"].sum())
            captured_events = int(selected["events"].sum())
            false_positives = reviewed_n - captured_events
            missed_events = total_events - captured_events
            true_negatives = total_non_events - false_positives
            precision = captured_events / reviewed_n if reviewed_n else 0.0
            recall = captured_events / total_events if total_events else 0.0
            fpr = false_positives / total_non_events if total_non_events else None
            fnr = missed_events / total_events if total_events else None
            f1_denominator = precision + recall
            f1 = (
                2.0 * precision * recall / f1_denominator
                if f1_denominator else 0.0
            )
            weighted_mean_probability = float(
                np.average(
                    selected["mean_predicted_probability"],
                    weights=selected["n"],
                )
            )
            rows.append({
                "repeat": int(repeat),
                "review_capacity_pct": int(capacity),
                "reviewed_applicants": reviewed_n,
                "total_applicants": total_n,
                "actual_review_share_pct": 100.0 * reviewed_n / total_n,
                "events_captured": captured_events,
                "events_missed": missed_events,
                "total_events": total_events,
                "precision_review_yield": precision,
                "event_recall_capture": recall,
                "event_capture_pct": 100.0 * recall,
                "false_positive_rate": fpr,
                "false_negative_rate": fnr,
                "f1": f1,
                "lift_vs_repeat_prevalence": (
                    precision / prevalence if prevalence > 0 else None
                ),
                "mean_predicted_probability_in_review_queue": weighted_mean_probability,
                "top_risk_deciles_included": int(n_deciles),
                "true_negatives_not_reviewed": int(true_negatives),
            })
    return pd.DataFrame(rows).sort_values(
        ["review_capacity_pct", "repeat"]
    ).reset_index(drop=True)


def summarize_capacity_scenarios(per_repeat: pd.DataFrame) -> pd.DataFrame:
    """Summarize repeat-to-repeat ranges without pooling repeated applicants."""
    metrics = (
        "actual_review_share_pct", "precision_review_yield",
        "event_recall_capture", "event_capture_pct", "false_positive_rate",
        "false_negative_rate", "f1", "lift_vs_repeat_prevalence",
        "mean_predicted_probability_in_review_queue",
    )
    rows = []
    for capacity, group in per_repeat.groupby("review_capacity_pct", sort=True):
        row = {
            "review_capacity_pct": int(capacity),
            "repeat_count": int(group["repeat"].nunique()),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"{metric}_min"] = float(values.min()) if len(values) else None
            row[f"{metric}_max"] = float(values.max()) if len(values) else None
        rows.append(row)
    return pd.DataFrame(rows)


def build_subgroup_watchlist(subgroups: pd.DataFrame):
    """Return descriptive Phase 4 subgroup flags; this is not fairness certification."""
    if subgroups.empty:
        return subgroups.copy(), {
            "groups_evaluated": 0,
            "groups_n_at_least_500": 0,
            "large_calibration_gap_flags": 0,
            "elevated_error_rate_flags": 0,
            "small_sample_flagged_groups": 0,
        }
    required = {
        "feature", "group", "n", "absolute_calibration_gap",
        "fpr_ratio_to_global", "fnr_ratio_to_global",
        "large_calibration_gap_flag", "elevated_error_rate_flag",
    }
    missing = sorted(required - set(subgroups.columns))
    if missing:
        raise ValueError(f"Nested subgroup artifact is missing columns: {missing}")

    frame = subgroups.copy()
    frame["n"] = pd.to_numeric(frame["n"], errors="raise").astype(int)
    for column in ("large_calibration_gap_flag", "elevated_error_rate_flag"):
        frame[column] = frame[column].fillna(False).astype(bool)
    frame["small_sample_caution"] = frame["n"] < 500
    flagged = frame[
        frame["large_calibration_gap_flag"] | frame["elevated_error_rate_flag"]
    ].copy()
    flagged["screening_note"] = np.where(
        flagged["small_sample_caution"],
        "Small group; uncertainty may be substantial. Descriptive screening only.",
        "Descriptive screening only; not a fair-lending determination.",
    )
    flagged = flagged.sort_values(
        ["large_calibration_gap_flag", "elevated_error_rate_flag", "n"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    summary = {
        "groups_evaluated": int(len(frame)),
        "groups_n_at_least_500": int((frame["n"] >= 500).sum()),
        "large_calibration_gap_flags": int(frame["large_calibration_gap_flag"].sum()),
        "elevated_error_rate_flags": int(frame["elevated_error_rate_flag"].sum()),
        "small_sample_flagged_groups": int(flagged["small_sample_caution"].sum()),
    }
    return flagged, summary


def json_records(frame: pd.DataFrame):
    """Produce JSON-safe records with nulls rather than NaN/NaT."""
    return json.loads(frame.to_json(orient="records"))


def upload_file(s3, path: Path, key: str, content_type: str):
    s3.upload_file(
        str(path), BUCKET, key, ExtraArgs={"ContentType": content_type}
    )
    remote_size = int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"])
    if remote_size != path.stat().st_size:
        raise RuntimeError(f"R2 upload size verification failed for {key}.")
    return {"r2_key": key, "bytes": remote_size}


def main():
    phase4_run_id = validate_run_id(PHASE4_RUN_ID)
    s3 = phase2.get_s3()
    phase4_prefix = f"phase4/reliability/runs/{phase4_run_id}"
    with tempfile.TemporaryDirectory(prefix="home-credit-phase5-") as tmp:
        root = Path(tmp)
        paths = {
            "report": root / "phase4_reliability_report.json",
            "deciles": root / "nested_risk_deciles.parquet",
            "subgroups": root / "nested_subgroup_metrics.parquet",
        }
        keys = {
            "report": f"{phase4_prefix}/phase4_reliability_report.json",
            "deciles": f"{phase4_prefix}/nested_risk_deciles.parquet",
            "subgroups": f"{phase4_prefix}/nested_subgroup_metrics.parquet",
        }
        for name, key in keys.items():
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(paths[name]))

        phase4_report = json.loads(paths["report"].read_text(encoding="utf-8"))
        if phase4_report.get("run_id") != phase4_run_id:
            raise RuntimeError("Phase 4 report run_id does not match requested artifact path.")
        protocol = phase4_report.get("protocol", {})
        if protocol.get("phase2_configuration_frozen") is not True:
            raise RuntimeError("Phase 4 did not record a frozen Phase 2 configuration.")
        if protocol.get("outer_validation_labels_used_for_threshold_selection") is not False:
            raise RuntimeError("Phase 4 threshold protocol is not leakage-safe.")
        if protocol.get("frozen_ensemble_model_count") != 9:
            raise RuntimeError("Expected the corrected nine-member frozen ensemble.")
        if protocol.get("outer_validation_ensemble_member_count") != 9:
            raise RuntimeError("Nested outer validation does not match the nine-member scorer.")
        if phase4_report.get("policy_approved") is True:
            raise RuntimeError("Phase 4 unexpectedly marks the lending policy approved.")

        frozen_threshold = float(phase4_report["frozen_calibration_and_threshold"]["threshold"])
        frozen_threshold_metrics = phase4_report.get(
            "frozen_calibration_and_threshold", {}
        ).get("development_oof_operating_metrics", {})
        manifest_key = phase4_report.get("frozen_manifest_r2_key")
        if not manifest_key:
            raise RuntimeError("Phase 4 report does not identify its frozen manifest.")
        manifest_path = root / "frozen_model_manifest.json"
        s3.head_object(Bucket=BUCKET, Key=manifest_key)
        s3.download_file(BUCKET, manifest_key, str(manifest_path))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("frozen_scorer_r2_key") != phase4_report.get("frozen_scorer_r2_key"):
            raise RuntimeError("Frozen scorer references do not match between report and manifest.")
        if manifest.get("frozen_scorer_sha256") is None:
            raise RuntimeError("Frozen scorer checksum is missing from manifest.")
        if int(manifest.get("ensemble_model_count", 0)) != 9:
            raise RuntimeError("Frozen manifest does not contain nine ensemble members.")
        if not np.isclose(float(manifest.get("frozen_threshold", np.nan)), frozen_threshold):
            raise RuntimeError("Frozen threshold differs between report and manifest.")

        deciles = pd.read_parquet(paths["deciles"])
        per_repeat = evaluate_capacity_scenarios(deciles, DEFAULT_CAPACITIES)
        capacity_summary = summarize_capacity_scenarios(per_repeat)
        subgroups = pd.read_parquet(paths["subgroups"])
        subgroup_watchlist, subgroup_summary = build_subgroup_watchlist(subgroups)

        phase5_run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "5 — capacity-constrained review policy research",
            "phase5_run_id": phase5_run_id,
            "phase4_source_run_id": phase4_run_id,
            "source_artifacts": keys,
            "frozen_model": {
                "scorer_r2_key": phase4_report["frozen_scorer_r2_key"],
                "scorer_sha256_from_manifest": manifest["frozen_scorer_sha256"],
                "ensemble_model_count": int(manifest["ensemble_model_count"]),
                "feature_count": int(manifest["feature_count"]),
                "frozen_threshold": frozen_threshold,
                "threshold_changed": False,
                "recalibration_performed": False,
                "model_refit_performed": False,
            },
            "review_capacity_method": {
                "method": "Rank applicants by each repeat's calibrated nested out-of-fold score and prioritize the top deciles for manual review.",
                "capacities_pct": list(DEFAULT_CAPACITIES),
                "capacity_resolution_pct": 10,
                "resolution_reason": "Phase 4 persisted per-decile aggregates, not row-level OOF probabilities; finer capacity cutoffs cannot be reconstructed faithfully.",
                "meaning": "Share of applicants prioritized for human review; not an approval or rejection rule.",
                "top_risk_decile_number": 1,
                "threshold_policy_changed": False,
            },
            "capacity_summary_across_repeats": json_records(capacity_summary),
            "capacity_metrics_by_repeat": json_records(per_repeat),
            "frozen_threshold_development_oof_metrics": frozen_threshold_metrics,
            "subgroup_monitoring": {
                "summary": subgroup_summary,
                "flagged_groups": json_records(subgroup_watchlist),
                "interpretation": "Descriptive monitoring only; not a fair-lending determination or evidence of causal discrimination.",
            },
            "external_evaluation": phase4_report.get("external_evaluation", {}),
            "policy_status": "research_only_not_approved",
            "limitations": [
                "The Phase 4 development pool and its nested OOF predictions are not an independent external cohort.",
                "The original Phase 1 holdout remains excluded and is not reused.",
                "Repeated nested-CV runs contain the same applicants; per-repeat results are summarized by mean and range, never pooled as independent observations.",
                "Review capacities are illustrative sensitivity points; no lender-specific staffing capacity, review cost, action benefit, or adverse-action framework was supplied.",
                "Only 10-percentage-point capacities are estimable from saved decile summaries; 5% or other within-decile cutoffs require row-level nested OOF scores.",
                "A top-k queue is a triage simulation, not an approved credit policy and not a change to the frozen scorer threshold.",
                "Subgroup flags are screening signals only; small samples, base rates, historical selection, label quality and measurement processes require careful review.",
                "No compatible independent labelled cohort was accessed or evaluated.",
            ],
        }

        outputs = {
            "capacity_tradeoff_by_repeat.csv": per_repeat,
            "capacity_tradeoff_summary.csv": capacity_summary,
            "subgroup_watchlist.csv": subgroup_watchlist,
        }
        artifact_meta = {}
        for filename, frame in outputs.items():
            local_path = root / filename
            frame.to_csv(local_path, index=False)
            artifact_meta[filename] = upload_file(
                s3, local_path,
                f"phase5/decision_policy/runs/{phase5_run_id}/{filename}",
                "text/csv",
            )
        report["artifacts"] = artifact_meta
        report_path = root / "decision_policy_report.json"
        report_path.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        report_meta = upload_file(
            s3, report_path,
            f"phase5/decision_policy/runs/{phase5_run_id}/decision_policy_report.json",
            "application/json",
        )
        for filename, frame in outputs.items():
            local_path = root / filename
            frame.to_csv(local_path, index=False)
            upload_file(
                s3, local_path, f"phase5/decision_policy/latest/{filename}", "text/csv"
            )
        upload_file(
            s3, report_path,
            "phase5/decision_policy/latest/decision_policy_report.json",
            "application/json",
        )

        print("PHASE5_DECISION_POLICY_SUCCESS", json.dumps({
            "phase5_run_id": phase5_run_id,
            "phase4_source_run_id": phase4_run_id,
            "capacities_pct": list(DEFAULT_CAPACITIES),
            "capacity_summary": report["capacity_summary_across_repeats"],
            "subgroup_summary": subgroup_summary,
            "policy_status": report["policy_status"],
            "report_r2_key": report_meta["r2_key"],
        }, sort_keys=True))


if __name__ == "__main__":
    main()
