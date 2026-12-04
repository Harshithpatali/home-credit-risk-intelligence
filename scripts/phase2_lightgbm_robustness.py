"""Repeated-fold robustness validation for the frozen LightGBM baseline vs reg_lambda=10.

Uses only the reconstructed Phase 1 development pool. Every repeat uses identical
stratified folds for both candidates. The prior Phase 1 holdout and Kaggle test
labels are never used. Candidate promotion is evidence-gated and never silently
replaces production artifacts.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

try:
    from .phase2_lightgbm_diagnostics import (
        BASE_PARAMS, BUCKET, TRAIN_KEY, build_pipeline, file_sha256,
        phase2_development_indices, probability_metrics, replace_infinite_values,
    )
except ImportError:
    from phase2_lightgbm_diagnostics import (
        BASE_PARAMS, BUCKET, TRAIN_KEY, build_pipeline, file_sha256,
        phase2_development_indices, probability_metrics, replace_infinite_values,
    )

REPEATS = 5
FOLDS = 3
SPLIT_SEED = 20261204
CANDIDATES = {
    "baseline": {},
    "reg_lambda_10": {"reg_lambda": 10.0},
}
SEGMENT_COLUMNS = (
    "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "ORGANIZATION_TYPE",
)
MIN_SEGMENT_ROWS = 100
CALIBRATION_BRIER_TOLERANCE = 0.001
CALIBRATION_LOGLOSS_TOLERANCE = 0.005


def repeated_fold_splits(x: pd.DataFrame, y: pd.Series):
    splitter = RepeatedStratifiedKFold(
        n_splits=FOLDS, n_repeats=REPEATS, random_state=SPLIT_SEED
    )
    return list(splitter.split(x, y))


def mean_t_interval(values, confidence: float = 0.95):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        raise ValueError("At least two repeated estimates are required.")
    mean = float(values.mean())
    sem = float(values.std(ddof=1) / np.sqrt(len(values)))
    critical = float(t.ppf((1 + confidence) / 2, df=len(values) - 1))
    return {
        "mean": mean,
        "lower": mean - critical * sem,
        "upper": mean + critical * sem,
        "confidence": confidence,
        "method": "two-sided Student-t interval across repeat-level paired deltas",
        "n_repeats": int(len(values)),
    }


def calibration_bins(y, probability, bins: int = 10):
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(probability)})
    frame["bin"] = pd.qcut(frame["p"], q=bins, duplicates="drop")
    grouped = frame.groupby("bin", observed=True).agg(
        rows=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")
    ).reset_index()
    grouped["absolute_calibration_gap"] = (
        grouped["mean_predicted"] - grouped["observed_rate"]
    ).abs()
    return grouped.drop(columns="bin").to_dict(orient="records")


def segment_metrics(x, y, predictions, candidate: str):
    rows = []
    for column in SEGMENT_COLUMNS:
        if column not in x.columns:
            continue
        values = x[column].astype("string").fillna("__MISSING__")
        for level in sorted(values.unique().tolist()):
            mask = values.eq(level).to_numpy()
            count = int(mask.sum())
            if count < MIN_SEGMENT_ROWS:
                continue
            yy = np.asarray(y)[mask]
            pp = np.asarray(predictions)[mask]
            if np.unique(yy).size < 2:
                pr_auc = None
                roc_auc = None
            else:
                pr_auc = float(average_precision_score(yy, pp))
                roc_auc = float(roc_auc_score(yy, pp))
            rows.append({
                "candidate": candidate,
                "segment_feature": column,
                "segment": str(level),
                "rows": count,
                "positive_rate": float(yy.mean()),
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
                "brier": float(np.mean((pp - yy) ** 2)),
                "mean_predicted_probability": float(pp.mean()),
                "observed_rate": float(yy.mean()),
                "calibration_gap": float(pp.mean() - yy.mean()),
            })
    return rows


def evaluate_repeated_cv(x, y, splits):
    predictions = {
        name: [np.full(len(y), np.nan, dtype=float) for _ in range(REPEATS)]
        for name in CANDIDATES
    }
    fold_rows = []
    for split_index, (train_idx, valid_idx) in enumerate(splits):
        repeat = split_index // FOLDS
        fold = split_index % FOLDS + 1
        for name, overrides in CANDIDATES.items():
            model = build_pipeline(
                x.iloc[train_idx], overrides={**BASE_PARAMS, **overrides},
                seed=SPLIT_SEED + split_index + 1,
            )
            model.fit(x.iloc[train_idx], y.iloc[train_idx])
            probability = model.predict_proba(x.iloc[valid_idx])[:, 1]
            predictions[name][repeat][valid_idx] = probability
            metrics = probability_metrics(y.iloc[valid_idx], probability)
            fold_rows.append({
                "candidate": name, "repeat": repeat + 1, "fold": fold,
                **metrics,
            })
            print("PHASE2_ROBUSTNESS_FOLD", json.dumps(fold_rows[-1], sort_keys=True))

    repeat_metrics = []
    for name, repeat_predictions in predictions.items():
        for repeat, probability in enumerate(repeat_predictions, start=1):
            if not np.isfinite(probability).all():
                raise RuntimeError(f"Incomplete OOF predictions for {name}, repeat {repeat}")
            repeat_metrics.append({
                "candidate": name, "repeat": repeat,
                **probability_metrics(y, probability),
            })

    repeat_frame = pd.DataFrame(repeat_metrics)
    deltas = []
    for repeat in range(1, REPEATS + 1):
        base = repeat_frame.query("candidate == 'baseline' and repeat == @repeat").iloc[0]
        candidate = repeat_frame.query(
            "candidate == 'reg_lambda_10' and repeat == @repeat"
        ).iloc[0]
        deltas.append({
            "repeat": repeat,
            "pr_auc_delta": float(candidate.pr_auc - base.pr_auc),
            "roc_auc_delta": float(candidate.roc_auc - base.roc_auc),
            "brier_delta": float(candidate.brier - base.brier),
            "log_loss_delta": float(candidate.log_loss - base.log_loss),
        })
    return predictions, fold_rows, repeat_metrics, deltas


def build_report(x, y, predictions, fold_rows, repeat_metrics, deltas, source_sha):
    pr_deltas = [row["pr_auc_delta"] for row in deltas]
    pr_ci = mean_t_interval(pr_deltas)
    mean_brier_delta = float(np.mean([r["brier_delta"] for r in deltas]))
    mean_logloss_delta = float(np.mean([r["log_loss_delta"] for r in deltas]))
    positive_repeats = sum(value > 0 for value in pr_deltas)
    passes = (
        pr_ci["lower"] > 0
        and positive_repeats >= 4
        and mean_brier_delta <= CALIBRATION_BRIER_TOLERANCE
        and mean_logloss_delta <= CALIBRATION_LOGLOSS_TOLERANCE
    )

    segments = []
    for candidate, repeated in predictions.items():
        # Each row is a separate valid OOF estimate. Average probabilities over
        # repeats to form a stable development-only segment audit.
        mean_probability = np.mean(np.vstack(repeated), axis=0)
        segments.extend(segment_metrics(x, y, mean_probability, candidate))

    calibration = {}
    overall = {}
    for candidate, repeated in predictions.items():
        mean_probability = np.mean(np.vstack(repeated), axis=0)
        overall[candidate] = probability_metrics(y, mean_probability)
        calibration[candidate] = calibration_bins(y, mean_probability)

    return {
        "project": "Home Credit Risk Intelligence",
        "phase": "2C — repeated-fold robustness validation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_train_sha256": source_sha,
        "protocol": {
            "development_pool": "Reconstructed Phase 1 80% development pool only",
            "splitter": "RepeatedStratifiedKFold",
            "folds_per_repeat": FOLDS,
            "repeats": REPEATS,
            "split_seed": SPLIT_SEED,
            "paired_splits": True,
            "same_model_seed_per_split_for_both_candidates": True,
            "phase1_holdout_used": False,
            "kaggle_test_used": False,
            "candidates": {
                "baseline": BASE_PARAMS,
                "reg_lambda_10": {**BASE_PARAMS, "reg_lambda": 10.0},
            },
            "confidence_interval": pr_ci["method"],
            "segment_minimum_rows": MIN_SEGMENT_ROWS,
        },
        "repeat_metrics": repeat_metrics,
        "paired_repeat_deltas": deltas,
        "pr_auc_delta_confidence_interval": pr_ci,
        "mean_calibration_deltas": {
            "brier": mean_brier_delta,
            "log_loss": mean_logloss_delta,
        },
        "positive_pr_auc_repeats": positive_repeats,
        "overall_metrics_using_mean_repeated_oof_probability": overall,
        "calibration_bins_using_mean_repeated_oof_probability": calibration,
        "segment_metrics_using_mean_repeated_oof_probability": segments,
        "decision": {
            "status": "robust_candidate" if passes else "not_frozen",
            "candidate": "reg_lambda_10",
            "rules": {
                "pr_auc_95pct_ci_lower_above_zero": pr_ci["lower"] > 0,
                "positive_pr_auc_repeats_at_least_4_of_5": positive_repeats >= 4,
                "mean_brier_delta_within_tolerance": mean_brier_delta <= CALIBRATION_BRIER_TOLERANCE,
                "mean_log_loss_delta_within_tolerance": mean_logloss_delta <= CALIBRATION_LOGLOSS_TOLERANCE,
            },
            "note": (
                "Passing labels this candidate as a robust development candidate only; "
                "it does not promote or overwrite a production model."
            ),
        },
        "segment_metrics": segments,
        "fold_metrics": fold_rows,
        "limitations": [
            "Repeated CV estimates are development evidence, not an independent external test.",
            "The Student-t interval uses five repeat-level paired deltas; it is an uncertainty summary, not a guarantee of generalization.",
            "Segment metrics are descriptive and may be noisy for small groups.",
            "No lending decision or causal interpretation is supported by these metrics.",
        ],
    }


def main():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")
    s3 = boto3.client(
        "s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto"
    )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-phase2-robustness-") as tmp:
        root = Path(tmp)
        source = root / "features_train.parquet"
        s3.download_file(BUCKET, TRAIN_KEY, str(source))
        source_sha = file_sha256(source)
        train = pd.read_parquet(source)
        if "TARGET" not in train or "SK_ID_CURR" not in train:
            raise ValueError("Training data must contain TARGET and SK_ID_CURR.")
        if train["SK_ID_CURR"].isna().any() or train["SK_ID_CURR"].duplicated().any():
            raise ValueError("Applicant IDs must be non-null and unique.")
        ids = train.pop("SK_ID_CURR").astype("int64").reset_index(drop=True)
        y_all = train.pop("TARGET").astype("int8").reset_index(drop=True)
        if y_all.isna().any() or set(y_all.unique()) != {0, 1}:
            raise ValueError("TARGET must be complete and binary.")
        x_all, _ = replace_infinite_values(train.reset_index(drop=True))
        development_idx, excluded_idx = phase2_development_indices(y_all)
        x = x_all.iloc[development_idx].reset_index(drop=True)
        y = y_all.iloc[development_idx].reset_index(drop=True)
        development_ids = ids.iloc[development_idx].reset_index(drop=True)
        splits = repeated_fold_splits(x, y)
        predictions, fold_rows, repeat_metrics, deltas = evaluate_repeated_cv(x, y, splits)
        report = build_report(
            x, y, predictions, fold_rows, repeat_metrics, deltas, source_sha
        )
        report["run_id"] = run_id
        report["data"] = {
            "labelled_rows": int(len(y_all)),
            "development_rows": int(len(y)),
            "phase1_holdout_rows_excluded": int(len(excluded_idx)),
            "positive_rate_development": float(y.mean()),
            "feature_count": int(x.shape[1]),
        }
        report_path = root / "robustness_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        oof = pd.DataFrame({"SK_ID_CURR": development_ids, "TARGET": y})
        for candidate, repeated in predictions.items():
            for repeat, probability in enumerate(repeated, start=1):
                oof[f"{candidate}_repeat_{repeat}"] = probability
            oof[f"{candidate}_mean_probability"] = np.mean(np.vstack(repeated), axis=0)
        oof_path = root / "robustness_oof.parquet"
        oof.to_parquet(oof_path, index=False, compression="zstd")
        segments_path = root / "robustness_segments.parquet"
        pd.DataFrame(report["segment_metrics"]).to_parquet(
            segments_path, index=False, compression="zstd"
        )

        prefix = f"phase2/robustness/runs/{run_id}"
        for path in (report_path, oof_path, segments_path):
            key = f"{prefix}/{path.name}"
            s3.upload_file(str(path), BUCKET, key)
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 upload verification failed: {key}")
            print("PHASE2_ROBUSTNESS_R2_OK", key, path.stat().st_size)
        for path, key, content_type in (
            (report_path, "phase2/robustness/latest/robustness_report.json", "application/json"),
            (oof_path, "phase2/robustness/latest/robustness_oof.parquet", None),
            (segments_path, "phase2/robustness/latest/robustness_segments.parquet", None),
        ):
            extra = {"ContentType": content_type} if content_type else {}
            s3.upload_file(str(path), BUCKET, key, ExtraArgs=extra)
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 latest upload verification failed: {key}")
        print("PHASE2_ROBUSTNESS_SUCCESS", run_id)
        print("PHASE2_ROBUSTNESS_DECISION", json.dumps(report["decision"], sort_keys=True))
        print("PHASE2_ROBUSTNESS_PR_CI", json.dumps(report["pr_auc_delta_confidence_interval"], sort_keys=True))


if __name__ == "__main__":
    main()
