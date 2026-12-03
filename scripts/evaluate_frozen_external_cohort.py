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
        }
        for key, path in (
            (COHORT_KEY, local["cohort"]),
            (COHORT_MANIFEST_KEY, local["cohort_manifest"]),
            (FROZEN_MANIFEST_KEY, local["frozen_manifest"]),
            (TRAIN_KEY, local["source_train"]),
        ):
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))
        cohort_meta = json.loads(local["cohort_manifest"].read_text(encoding="utf-8"))
        require_external_manifest(cohort_meta)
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
        actual = [c for c in cohort.columns if c not in {"SK_ID_CURR", "TARGET"}]
        if actual != feature_names:
            missing = sorted(set(feature_names) - set(actual))
            extra = sorted(set(actual) - set(feature_names))
            raise ValueError(f"External feature schema mismatch. Missing={missing[:20]}, extra={extra[:20]}")
        source_ids = pd.read_parquet(local["source_train"], columns=["SK_ID_CURR"])["SK_ID_CURR"]
        overlap = set(source_ids.astype("int64")) & set(cohort["SK_ID_CURR"].astype("int64"))
        if overlap:
            raise ValueError(f"External cohort contains {len(overlap)} historical Home Credit IDs.")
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
