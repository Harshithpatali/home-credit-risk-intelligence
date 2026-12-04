"""Evaluate the frozen model and threshold on a compatible external cohort only."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from phase2_lightgbm_diagnostics import get_s3
from phase4_nested_validation import (
    binary_metrics, require_external_manifest, apply_platt,
    predict_development_ensemble,
)

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
COHORT_KEY = os.getenv("EXTERNAL_COHORT_R2_KEY", "")
COHORT_MANIFEST_KEY = os.getenv("EXTERNAL_COHORT_MANIFEST_R2_KEY", "")
FROZEN_MANIFEST_KEY = "phase4/frozen/latest/frozen_model_manifest.json"
TRAIN_KEY = "features/latest/features_train.parquet"
TEST_KEY = "features/latest/features_test.parquet"


def feature_schema_sha256(feature_names):
    payload = json.dumps(list(feature_names), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_evidence_bundle(s3, key, bucket, expected_categories):
    """Download and checksum every evidence artifact; reject incomplete bundles."""
    import urllib.request

    obj = s3.get_object(Bucket=bucket, Key=key)
    bundle = json.loads(obj["Body"].read())
    if bundle.get("version") != 1 or not isinstance(bundle.get("artifacts"), list):
        raise ValueError("Unsupported or malformed external evidence bundle.")
    seen = set()
    for item in bundle["artifacts"]:
        category = item.get("category")
        uri = item.get("uri")
        digest = item.get("sha256")
        if (category not in expected_categories or not uri or not digest or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest.lower())):
            raise ValueError("Evidence bundle contains an invalid artifact entry.")
        if category in seen:
            raise ValueError(f"Duplicate evidence category: {category}")
        seen.add(category)
        if uri.startswith("r2://"):
            object_key = uri[5:]
            evidence_obj = s3.get_object(Bucket=bucket, Key=object_key)
            content = evidence_obj["Body"].read()
        elif uri.startswith("https://"):
            with urllib.request.urlopen(uri, timeout=30) as response:
                content = response.read()
        else:
            raise ValueError("Evidence artifact URI must use r2:// or https://.")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Evidence checksum mismatch for category {category}.")
    missing = expected_categories - seen
    if missing:
        raise ValueError(f"Evidence bundle missing categories: {sorted(missing)}")
    return hashlib.sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(), bundle



def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if not COHORT_KEY or not COHORT_MANIFEST_KEY:
        raise RuntimeError("External cohort object and manifest keys are required.")
    s3 = get_s3()
    with tempfile.TemporaryDirectory(prefix="hc-external-eval-") as tmp:
        root = Path(tmp)
        local = {
            "cohort": root / "cohort.parquet",
            "cohort_manifest": root / "cohort_manifest.json",
            "frozen_manifest": root / "frozen_manifest.json",
            "source_train": root / "source_train.parquet",
            "source_test": root / "source_test.parquet",
        }
        for key, path in (
            (COHORT_KEY, local["cohort"]),
            (COHORT_MANIFEST_KEY, local["cohort_manifest"]),
            (FROZEN_MANIFEST_KEY, local["frozen_manifest"]),
            (TRAIN_KEY, local["source_train"]),
            (TEST_KEY, local["source_test"]),
        ):
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))
        cohort_meta = json.loads(local["cohort_manifest"].read_text(encoding="utf-8"))
        require_external_manifest(cohort_meta)
        evidence_digest, evidence_bundle = verify_evidence_bundle(
            s3, cohort_meta["evidence_bundle_r2_key"], BUCKET,
            {"source_and_license", "target_definition_and_maturity",
             "applicant_independence", "feature_lineage_and_point_in_time"}
        )
        freeze = json.loads(local["frozen_manifest"].read_text(encoding="utf-8"))
        scorer_key = freeze["frozen_scorer_r2_key"]
        scorer_path = root / "scorer.joblib"
        s3.head_object(Bucket=BUCKET, Key=scorer_key)
        s3.download_file(BUCKET, scorer_key, str(scorer_path))
        scorer_sha = sha256_file(scorer_path)
        if scorer_sha != freeze["frozen_scorer_sha256"]:
            raise RuntimeError("Frozen scorer checksum mismatch; refusing evaluation.")
        frozen = joblib.load(scorer_path)
        cohort = pd.read_parquet(local["cohort"])
        if not {"SK_ID_CURR", "TARGET"}.issubset(cohort.columns):
            raise ValueError("External cohort must contain SK_ID_CURR and TARGET.")
        if cohort["SK_ID_CURR"].isna().any() or cohort["SK_ID_CURR"].duplicated().any():
            raise ValueError("External applicant IDs must be complete and unique.")
        if cohort["TARGET"].isna().any() or set(cohort["TARGET"].unique()) != {0, 1}:
            raise ValueError("External TARGET must be complete and binary.")
        feature_names = freeze["feature_names"]
        if feature_schema_sha256(feature_names) != cohort_meta["feature_schema_sha256"]:
            raise ValueError("External cohort feature-schema fingerprint does not match frozen feature order.")
        actual = [c for c in cohort.columns if c not in {"SK_ID_CURR", "TARGET"}]
        if actual != feature_names:
            missing = sorted(set(feature_names) - set(actual))
            extra = sorted(set(actual) - set(feature_names))
            raise ValueError(f"External feature schema mismatch. Missing={missing[:20]}, extra={extra[:20]}")
        source_train_ids = pd.read_parquet(local["source_train"], columns=["SK_ID_CURR"])["SK_ID_CURR"]
        source_test_ids = pd.read_parquet(local["source_test"], columns=["SK_ID_CURR"])["SK_ID_CURR"]
        source_ids = pd.concat([source_train_ids, source_test_ids], ignore_index=True)
        if source_ids.isna().any():
            raise ValueError("Historical Home Credit source contains null applicant IDs.")
        overlap = set(source_ids.astype("int64")) & set(cohort["SK_ID_CURR"].astype("int64"))
        if overlap:
            raise ValueError(f"External cohort contains {len(overlap)} historical Home Credit IDs across train/test.")
        x = cohort[feature_names].copy()
        for col in x.select_dtypes(include=["number"]).columns:
            x[col] = x[col].replace([np.inf, -np.inf], np.nan)
        if "models" in frozen:
            raw = predict_development_ensemble(frozen["models"], x)
        else:
            raise RuntimeError(
                "Legacy single-model frozen scorer is incompatible with the "
                "ensemble-aligned external evaluation protocol."
            )
        p = apply_platt(raw, frozen["calibration"])
        y = cohort["TARGET"].astype("int8").to_numpy()
        threshold = float(freeze["frozen_threshold"])
        report = {
            "evaluation_type": "frozen_external_cohort",
            "cohort_manifest": cohort_meta,
            "cohort_rows": int(len(cohort)),
            "positive_rate": float(y.mean()),
            "frozen_scorer_sha256_verified": scorer_sha,
            "evidence_bundle_sha256": evidence_digest,
            "evidence_categories_verified": sorted({x["category"] for x in evidence_bundle["artifacts"]}),
            "feature_schema_sha256_verified": cohort_meta["feature_schema_sha256"],
            "frozen_model_sha256": freeze["development_refit_model_sha256"],
            "scoring_architecture": freeze.get("scoring_architecture"),
            "ensemble_model_count": frozen.get("ensemble_model_count"),
            "ensemble_aggregation": frozen.get("ensemble_aggregation"),
            "frozen_threshold": threshold,
            "threshold_changed": False,
            "recalibration_performed": False,
            "metrics": {
                "pr_auc": float(average_precision_score(y, p)),
                "roc_auc": float(roc_auc_score(y, p)),
                "brier": float(brier_score_loss(y, p)),
                "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1-1e-7))),
                **binary_metrics(y, p, threshold),
            },
            "limitations": [
                "Only the frozen model, calibrator and threshold were evaluated; no fitting or threshold changes were allowed.",
                "Validity depends on independently evidenced target compatibility, label maturity, licensing and feature lineage.",
            ],
        }
        out = root / "external_evaluation_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        run_id = pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%SZ")
        key = f"phase4/external_evaluation/runs/{run_id}/external_evaluation_report.json"
        s3.upload_file(str(out), BUCKET, key, ExtraArgs={"ContentType": "application/json"})
        if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != out.stat().st_size:
            raise RuntimeError("External evaluation report upload verification failed.")
        s3.upload_file(str(out), BUCKET, "phase4/external_evaluation/latest/external_evaluation_report.json")
        print("EXTERNAL_EVALUATION_SUCCESS", json.dumps({
            "run_id": run_id, "rows": len(cohort), "threshold": threshold,
            "metrics": report["metrics"], "r2_key": key,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
