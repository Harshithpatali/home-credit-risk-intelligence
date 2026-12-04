"""Second-round, matched-fold LightGBM tuning for Home Credit.

This is intentionally separate from phase2_lightgbm_diagnostics.py: the original
Phase 2 baseline and its artifacts are immutable reference outputs. The script
reconstructs the same Phase 1 development pool and the same 3-fold split seed,
then evaluates one-factor-at-a-time experiments with fold-local class weights.
The previously evaluated Phase 20% holdout and the unlabelled Kaggle test set
are never used for tuning or model selection.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

try:
    from .phase2_lightgbm_diagnostics import (
        BASE_PARAMS, BUCKET, N_SPLITS, SEED, TRAIN_KEY,
        build_pipeline, file_sha256, phase2_development_indices,
        probability_metrics, replace_infinite_values,
    )
except ImportError:
    from phase2_lightgbm_diagnostics import (
        BASE_PARAMS, BUCKET, N_SPLITS, SEED, TRAIN_KEY,
        build_pipeline, file_sha256, phase2_development_indices,
        probability_metrics, replace_infinite_values,
    )

# Every experiment changes one parameter family relative to the frozen baseline.
# Learning-rate/estimator pairs approximately preserve the boosting budget.
CONFIGS = {
    "baseline_reference": {},
    "learning_rate_002_estimators_1100": {
        "learning_rate": 0.02, "n_estimators": 1100,
    },
    "learning_rate_005_estimators_450": {
        "learning_rate": 0.05, "n_estimators": 450,
    },
    "num_leaves_15": {"num_leaves": 15},
    "num_leaves_63": {"num_leaves": 63},
    "min_child_samples_75": {"min_child_samples": 75},
    "min_child_samples_250": {"min_child_samples": 250},
    "reg_alpha_05": {"reg_alpha": 0.5},
    "reg_lambda_10": {"reg_lambda": 10.0},
    "row_subsample_070": {"subsample": 0.70},
    "row_subsample_095": {"subsample": 0.95},
    "feature_subsample_070": {"colsample_bytree": 0.70},
    "feature_subsample_095": {"colsample_bytree": 0.95},
    "scale_pos_weight_1x": {"scale_pos_weight_multiplier": 1.0},
    "scale_pos_weight_15x": {"scale_pos_weight_multiplier": 1.5},
    "scale_pos_weight_2x": {"scale_pos_weight_multiplier": 2.0},
}

SPECIAL_PARAMS = {"scale_pos_weight_multiplier"}


def build_experiment_params(overrides: dict, y_train: pd.Series | np.ndarray) -> dict:
    """Resolve fold-local imbalance weighting without looking at validation labels."""
    params = {**BASE_PARAMS, **overrides}
    multiplier = params.pop("scale_pos_weight_multiplier", None)
    if multiplier is not None:
        values = np.asarray(y_train)
        positives = int(np.sum(values == 1))
        negatives = int(np.sum(values == 0))
        if positives == 0 or negatives == 0:
            raise ValueError("Both target classes are required to calculate scale_pos_weight.")
        params["scale_pos_weight"] = float(negatives / positives * multiplier)
        params["class_weight"] = None
    return params


def run_matched_experiments(x: pd.DataFrame, y: pd.Series, folds):
    """Evaluate all configurations on identical folds and return OOF results."""
    rows = []
    predictions = {}
    for name, overrides in CONFIGS.items():
        oof = np.full(len(y), np.nan, dtype=np.float64)
        fold_rows = []
        for fold_number, (train_idx, valid_idx) in enumerate(folds, start=1):
            y_train = y.iloc[train_idx]
            params = build_experiment_params(overrides, y_train)
            model = build_pipeline(
                x.iloc[train_idx], overrides=params, seed=SEED + fold_number
            )
            model.fit(x.iloc[train_idx], y_train)
            probability = model.predict_proba(x.iloc[valid_idx])[:, 1]
            oof[valid_idx] = probability
            fold_rows.append({
                "fold": fold_number,
                **probability_metrics(y.iloc[valid_idx], probability),
                "training_positive_rate": float(y_train.mean()),
                "scale_pos_weight": params.get("scale_pos_weight"),
            })
            print("PHASE2_TUNING_FOLD", json.dumps({
                "configuration": name, **fold_rows[-1],
            }, sort_keys=True))
        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete OOF predictions for {name}")
        row = {
            "configuration": name,
            "parameters": {
                key: value for key, value in {
                    **BASE_PARAMS, **overrides,
                }.items() if key != "scale_pos_weight_multiplier"
            },
            "fold_metrics": fold_rows,
            "fold_metric_summary": _fold_summary(fold_rows),
            "oof_metrics": probability_metrics(y, oof),
        }
        if "scale_pos_weight_multiplier" in overrides:
            row["scale_pos_weight_multiplier"] = overrides["scale_pos_weight_multiplier"]
            row["scale_pos_weight_fold_values"] = [
                item["scale_pos_weight"] for item in fold_rows
            ]
        rows.append(row)
        predictions[name] = oof
        print("PHASE2_TUNING_CONFIG", json.dumps(row, sort_keys=True))
    return rows, predictions


def _fold_summary(fold_rows: list[dict]) -> dict:
    summary = {}
    for metric in ("pr_auc", "roc_auc", "brier", "log_loss"):
        values = np.asarray([row[metric] for row in fold_rows], dtype=float)
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary


def _s3_client():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")
    return boto3.client(
        "s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto"
    )


def main() -> None:
    s3 = _s3_client()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-phase2-tuning-") as tmp:
        root = Path(tmp)
        train_path = root / "features_train.parquet"
        s3.head_object(Bucket=BUCKET, Key=TRAIN_KEY)
        s3.download_file(BUCKET, TRAIN_KEY, str(train_path))
        source_sha256 = file_sha256(train_path)
        train = pd.read_parquet(train_path)
        if "TARGET" not in train or "SK_ID_CURR" not in train:
            raise ValueError("Training data must contain TARGET and SK_ID_CURR.")
        if train["SK_ID_CURR"].isna().any() or train["SK_ID_CURR"].duplicated().any():
            raise ValueError("Applicant IDs must be non-null and unique.")
        if train["TARGET"].isna().any() or set(train["TARGET"].unique()) != {0, 1}:
            raise ValueError("TARGET must be complete and binary.")

        ids = train.pop("SK_ID_CURR").astype("int64").reset_index(drop=True)
        y_all = train.pop("TARGET").astype("int8").reset_index(drop=True)
        x_all, infinity_counts = replace_infinite_values(train.reset_index(drop=True))
        development_idx, excluded_holdout_idx = phase2_development_indices(y_all)
        x = x_all.iloc[development_idx].reset_index(drop=True)
        y = y_all.iloc[development_idx].reset_index(drop=True)
        development_ids = ids.iloc[development_idx].reset_index(drop=True)

        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        folds = list(splitter.split(x, y))
        experiments, predictions = run_matched_experiments(x, y, folds)
        selected = max(
            experiments,
            key=lambda row: (
                row["oof_metrics"]["pr_auc"],
                -row["oof_metrics"]["brier"],
            ),
        )
        baseline = next(
            row for row in experiments
            if row["configuration"] == "baseline_reference"
        )
        deltas = {
            row["configuration"]: {
                metric: row["oof_metrics"][metric] - baseline["oof_metrics"][metric]
                for metric in ("pr_auc", "roc_auc", "brier", "log_loss")
            }
            for row in experiments
        }

        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "2B — controlled LightGBM tuning",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "train_r2_key": TRAIN_KEY,
                "train_parquet_sha256": source_sha256,
                "github_sha": os.getenv("GITHUB_SHA"),
            },
            "protocol": {
                "validation": (
                    "Same 3-fold StratifiedKFold split as Phase 2, over the original "
                    "Phase 1 80% development pool only."
                ),
                "split_seed": SEED,
                "phase1_holdout_random_state": 42,
                "phase1_holdout_rows_excluded": int(len(excluded_holdout_idx)),
                "phase1_holdout_used_for_tuning": False,
                "test_data_used": False,
                "selection": "OOF PR-AUC, Brier score tie-breaker",
                "design": (
                    "One-factor-at-a-time comparisons against the exact Phase 2 BASE_PARAMS; "
                    "learning-rate/estimator pairs approximately preserve boosting budget. "
                    "scale_pos_weight is calculated from each training fold only."
                ),
                "baseline_reference": BASE_PARAMS,
                "notebook_benchmark": (
                    "Not overwritten or treated as equivalent. The original notebook "
                    "benchmark must remain separately versioned with its own split, "
                    "feature set and parameter metadata."
                ),
            },
            "data": {
                "labelled_rows": int(len(y_all)),
                "development_rows": int(len(y)),
                "phase1_holdout_rows_excluded": int(len(excluded_holdout_idx)),
                "positive_rate_development": float(y.mean()),
                "feature_count": int(x.shape[1]),
                "infinite_values_converted_to_missing": int(sum(infinity_counts.values())),
            },
            "experiments": experiments,
            "baseline_metrics": baseline["oof_metrics"],
            "deltas_vs_baseline": deltas,
            "selection": {
                "configuration": selected["configuration"],
                "parameters": selected["parameters"],
                "oof_metrics": selected["oof_metrics"],
                "selection_is_development_only": True,
            },
            "limitations": [
                "OOF results are development evidence, not an independent external test.",
                "The Phase 1 holdout was evaluated previously and is excluded from this tuning.",
                "One-factor-at-a-time experiments do not establish optimal joint hyperparameters.",
                "scale_pos_weight may improve ranking while degrading probability calibration.",
                "The original notebook benchmark is not available as an exact reproducible baseline in this script.",
            ],
        }
        report_path = root / "lightgbm_tuning_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        prediction_frame = pd.DataFrame({
            "SK_ID_CURR": development_ids,
            "TARGET": y,
            **{f"oof_{name}": values for name, values in predictions.items()},
        })
        predictions_path = root / "lightgbm_tuning_oof.parquet"
        prediction_frame.to_parquet(predictions_path, index=False, compression="zstd")

        run_prefix = f"phase2/tuning/runs/{run_id}"
        for path in (report_path, predictions_path):
            key = f"{run_prefix}/{path.name}"
            s3.upload_file(str(path), BUCKET, key)
            metadata = s3.head_object(Bucket=BUCKET, Key=key)
            if int(metadata["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 upload verification failed: {key}")
            print("PHASE2_TUNING_R2_OK", key, path.stat().st_size)
        s3.upload_file(
            str(report_path), BUCKET,
            "phase2/tuning/latest/lightgbm_tuning_report.json",
            ExtraArgs={"ContentType": "application/json"},
        )
        s3.upload_file(
            str(predictions_path), BUCKET,
            "phase2/tuning/latest/lightgbm_tuning_oof.parquet",
        )
        print("PHASE2_TUNING_SUCCESS", run_id)
        print("PHASE2_TUNING_SELECTED", json.dumps(report["selection"], sort_keys=True))


if __name__ == "__main__":
    main()
