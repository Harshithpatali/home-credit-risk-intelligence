"""Leakage-aware calibration and decision-threshold audit from Phase 2C OOF artifacts.

Uses only the verified development-pool OOF predictions. Calibration is evaluated
with applicant-level cross-fitting: each applicant's calibrated probability comes
from a calibrator fitted without that applicant. Threshold/cost results are
development policy sensitivity analyses, not independent performance estimates.
No model or production artifact is promoted or overwritten.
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

CANDIDATES = ("baseline", "reg_lambda_10")
REPEATS = 5
CALIBRATION_FOLDS = 5
SPLIT_SEED = 20261205
COST_RATIOS = (1, 2, 5, 10, 20)  # false-negative cost / false-positive cost
EPS = 1e-6


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def _logit(p):
    p = _clip(p)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibration_bins(y, p, bins=10):
    frame = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": _clip(p)})
    frame["bin"] = pd.qcut(frame["p"], q=bins, duplicates="drop")
    grouped = frame.groupby("bin", observed=True).agg(
        rows=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")
    ).reset_index()
    grouped["absolute_gap"] = (grouped["mean_predicted"] - grouped["observed_rate"]).abs()
    return grouped.drop(columns="bin").to_dict(orient="records")


def calibration_intercept_slope(y, p):
    """Estimate logistic calibration intercept and slope from evaluation predictions."""
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(_logit(p), np.asarray(y, dtype=int))
    return {"intercept": float(model.intercept_[0]), "slope": float(model.coef_[0, 0])}


def probability_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = _clip(p)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_probability": float(p.mean()),
        "observed_rate": float(y.mean()),
    }


def crossfit_calibrators(y, raw_probability, seed=SPLIT_SEED):
    """Return out-of-fold sigmoid and isotonic probabilities; no row fits its own calibrator."""
    y = np.asarray(y, dtype=int)
    raw = _clip(raw_probability)
    splitter = StratifiedKFold(n_splits=CALIBRATION_FOLDS, shuffle=True, random_state=seed)
    result = {
        "sigmoid": np.full(len(y), np.nan),
        "isotonic": np.full(len(y), np.nan),
    }
    for train_idx, valid_idx in splitter.split(raw.reshape(-1, 1), y):
        sigmoid = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        sigmoid.fit(_logit(raw[train_idx]), y[train_idx])
        result["sigmoid"][valid_idx] = sigmoid.predict_proba(_logit(raw[valid_idx]))[:, 1]

        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS)
        isotonic.fit(raw[train_idx], y[train_idx])
        result["isotonic"][valid_idx] = isotonic.predict(raw[valid_idx])
    if any(not np.isfinite(values).all() for values in result.values()):
        raise RuntimeError("Cross-fitted calibration predictions are incomplete.")
    return result


def threshold_cost_curve(y, p, fn_to_fp_cost_ratio):
    """Vectorised empirical cost-minimising threshold; exploratory, not unbiased evaluation."""
    y = np.asarray(y, dtype=np.int8)
    p = _clip(p)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("y and p must be non-empty one-dimensional arrays of equal length.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only binary labels.")
    if fn_to_fp_cost_ratio < 1:
        raise ValueError("fn_to_fp_cost_ratio must be at least 1.")

    # Sorting once makes all candidate-threshold confusion counts O(n log n)
    # overall, rather than rescanning the full applicant array for every score.
    sorted_p = np.sort(p)
    thresholds = np.unique(np.concatenate(([0.0], sorted_p, [1.0 + EPS])))
    first_positive = np.searchsorted(sorted_p, thresholds, side="left")
    predicted_positive = len(y) - first_positive
    total_positive = int(y.sum())

    # For each threshold, count true positives among the predicted-positive tail.
    order = np.argsort(p, kind="stable")
    sorted_y = y[order]
    suffix_tp = np.concatenate((np.cumsum(sorted_y[::-1], dtype=np.int64)[::-1], [0]))
    tp = suffix_tp[first_positive]
    fp = predicted_positive - tp
    fn = total_positive - tp
    costs = (fp + fn_to_fp_cost_ratio * fn) / len(y)
    best_index = int(np.argmin(costs))

    return {
        "fn_to_fp_cost_ratio": int(fn_to_fp_cost_ratio),
        "threshold": float(thresholds[best_index]),
        "false_positives": int(fp[best_index]),
        "false_negatives": int(fn[best_index]),
        "flag_rate": float(predicted_positive[best_index] / len(y)),
        "empirical_cost_per_applicant_in_fp_cost_units": float(costs[best_index]),
    }


def audit_candidate(y, raw_probability, repeat_probabilities):
    raw = _clip(raw_probability)
    crossfit = crossfit_calibrators(y, raw)
    predictions = {"raw": raw, **crossfit}
    metric_rows = {}
    reliability = {}
    for name, probability in predictions.items():
        metric_rows[name] = {
            **probability_metrics(y, probability),
            "calibration_intercept_slope": calibration_intercept_slope(y, probability),
        }
        reliability[name] = calibration_bins(y, probability)

    threshold_rows = []
    for method, probability in predictions.items():
        for ratio in COST_RATIOS:
            threshold_rows.append({
                "probability_method": method,
                **threshold_cost_curve(y, probability, ratio),
            })

    repeat_threshold_rows = []
    for repeat, probability in enumerate(repeat_probabilities, start=1):
        for ratio in COST_RATIOS:
            repeat_threshold_rows.append({
                "repeat": repeat,
                **threshold_cost_curve(y, probability, ratio),
            })

    return {
        "metrics": metric_rows,
        "reliability_bins": reliability,
        "threshold_cost_sensitivity": threshold_rows,
        "repeat_level_raw_threshold_sensitivity": repeat_threshold_rows,
    }


def build_report(oof: pd.DataFrame):
    required = {"SK_ID_CURR", "TARGET"}
    required |= {f"{candidate}_mean_probability" for candidate in CANDIDATES}
    required |= {f"{candidate}_repeat_{i}" for candidate in CANDIDATES for i in range(1, REPEATS + 1)}
    missing = sorted(required - set(oof.columns))
    if missing:
        raise ValueError(f"OOF artifact missing required columns: {missing}")
    if oof["SK_ID_CURR"].isna().any() or oof["SK_ID_CURR"].duplicated().any():
        raise ValueError("Applicant IDs must be non-null and unique.")
    y = oof["TARGET"].to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("TARGET must be complete and binary.")

    candidates = {}
    for candidate in CANDIDATES:
        raw = oof[f"{candidate}_mean_probability"].to_numpy(dtype=float)
        repeats = [
            oof[f"{candidate}_repeat_{i}"].to_numpy(dtype=float)
            for i in range(1, REPEATS + 1)
        ]
        all_p = np.column_stack([raw, *repeats])
        if not np.isfinite(all_p).all() or (all_p < 0).any() or (all_p > 1).any():
            raise ValueError(f"{candidate} probabilities must be finite and in [0, 1].")
        candidates[candidate] = audit_candidate(y, raw, repeats)

    return {
        "project": "Home Credit Risk Intelligence",
        "phase": "2D — cross-fitted calibration and decision-threshold audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_artifact": "phase2/robustness/latest/robustness_oof.parquet",
        "protocol": {
            "rows": int(len(oof)),
            "positive_rate": float(y.mean()),
            "unique_applicant_ids": int(oof["SK_ID_CURR"].nunique()),
            "calibration": "5-fold applicant-level cross-fitting; each evaluated applicant excluded from its calibrator fit",
            "calibration_methods": ["sigmoid (Platt-style logistic)", "isotonic"],
            "threshold_policy": "empirical cost sensitivity over explicitly hypothetical FN:FP cost ratios",
            "fn_to_fp_cost_ratios": list(COST_RATIOS),
            "phase1_holdout_used": False,
            "kaggle_test_used": False,
            "promotion": False,
        },
        "candidates": candidates,
        "limitations": [
            "OOF predictions are development-pool estimates, not an independent external test.",
            "Calibrators are cross-fitted on development OOF predictions; a final deployable calibrator still requires a separately defined fit procedure.",
            "Empirical thresholds minimise cost on the same development pool and are exploratory policy sensitivities, not unbiased policy-performance estimates.",
            "FN:FP cost ratios are illustrative; no real lending economics or business costs were supplied.",
            "No approval or rejection decision is authorised by this audit.",
        ],
        "decision": {
            "status": "calibration_audit_complete_policy_not_approved",
            "candidate": "reg_lambda_10",
            "production_promotion": False,
        },
    }


def main():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")
    bucket = os.getenv("R2_BUCKET", "home-credit-risk-data")
    client = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-phase2d-calibration-") as tmp:
        root = Path(tmp)
        source = root / "robustness_oof.parquet"
        client.download_file(bucket, "phase2/robustness/latest/robustness_oof.parquet", str(source))
        oof = pd.read_parquet(source)
        report = build_report(oof)
        report["run_id"] = run_id
        report["source_oof_sha256"] = __import__("hashlib").sha256(source.read_bytes()).hexdigest()
        report_path = root / "calibration_threshold_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        details_path = root / "calibration_threshold_reliability.parquet"
        rows = []
        for candidate, content in report["candidates"].items():
            for method, bins in content["reliability_bins"].items():
                for index, item in enumerate(bins, start=1):
                    rows.append({"candidate": candidate, "method": method, "bin": index, **item})
        pd.DataFrame(rows).to_parquet(details_path, index=False, compression="zstd")

        prefix = f"phase2/calibration/runs/{run_id}"
        for path in (report_path, details_path):
            key = f"{prefix}/{path.name}"
            client.upload_file(str(path), bucket, key)
            if int(client.head_object(Bucket=bucket, Key=key)["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 upload verification failed: {key}")
            print("PHASE2_CALIBRATION_R2_OK", key, path.stat().st_size)
        for path, key in (
            (report_path, "phase2/calibration/latest/calibration_threshold_report.json"),
            (details_path, "phase2/calibration/latest/calibration_threshold_reliability.parquet"),
        ):
            client.upload_file(str(path), bucket, key)
            if int(client.head_object(Bucket=bucket, Key=key)["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 latest upload verification failed: {key}")
        print("PHASE2_CALIBRATION_SUCCESS", run_id)
        print("PHASE2_CALIBRATION_DECISION", json.dumps(report["decision"], sort_keys=True))
        print("PHASE2_CALIBRATION_METRICS", json.dumps({
            candidate: data["metrics"] for candidate, data in report["candidates"].items()
        }, sort_keys=True))


if __name__ == "__main__":
    main()
