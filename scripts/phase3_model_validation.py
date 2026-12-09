"""Phase 3 repeated OOF validation for Home Credit Risk Intelligence.

Development-only diagnostics for the frozen Phase 2 LightGBM specification.
The previously evaluated Phase 1 holdout is excluded; Kaggle test labels are
never read. This stage does not tune parameters or publish a new model.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

try:
    from . import phase2_lightgbm_diagnostics as phase2
except ImportError:
    import phase2_lightgbm_diagnostics as phase2

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
PHASE1_HOLDOUT_SEED = 42
N_SPLITS = 3
REPEAT_SEEDS = (20261203, 20261204, 20261205)
SELECTED_CONFIG = "shallow_trees"
MIN_SUBGROUP_N = 500
AUDIT_FIELDS = (
    "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "ORGANIZATION_TYPE",
    "CODE_GENDER", "NAME_EDUCATION_TYPE",
)


def safe_ratio(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def wilson_interval(events: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None, None
    rate = events / n
    denom = 1.0 + z * z / n
    center = (rate + z * z / (2.0 * n)) / denom
    radius = z * np.sqrt((rate * (1.0 - rate) + z * z / (4.0 * n)) / n) / denom
    return float(max(0.0, center - radius)), float(min(1.0, center + radius))


def equal_frequency_bins(y, p, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    q = min(n_bins, len(frame))
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), q=q, labels=False,
                           duplicates="drop") + 1
    rows = []
    for bin_id, group in frame.groupby("bin", sort=True):
        n, events = int(len(group)), int(group["y"].sum())
        lo, hi = wilson_interval(events, n)
        rows.append({
            "bin": int(bin_id), "n": n, "events": events,
            "mean_predicted_probability": float(group["p"].mean()),
            "observed_positive_rate": float(group["y"].mean()),
            "observed_rate_ci95_low": lo, "observed_rate_ci95_high": hi,
            "absolute_calibration_gap": float(abs(group["p"].mean() - group["y"].mean())),
        })
    return pd.DataFrame(rows)


def risk_deciles(y, p, repeat: int) -> pd.DataFrame:
    frame = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    q = min(10, len(frame))
    ascending = pd.qcut(frame["p"].rank(method="first"), q=q, labels=False,
                        duplicates="drop")
    frame["risk_decile"] = q - ascending.astype(int)  # 1 = highest risk
    prevalence = float(frame["y"].mean())
    total_events = int(frame["y"].sum())
    rows, cumulative = [], 0
    for decile, group in frame.groupby("risk_decile", sort=True):
        n, events = int(len(group)), int(group["y"].sum())
        cumulative += events
        rows.append({
            "repeat": repeat, "risk_decile": int(decile), "n": n, "events": events,
            "mean_predicted_probability": float(group["p"].mean()),
            "observed_positive_rate": float(group["y"].mean()),
            "lift_vs_development_prevalence": safe_ratio(float(group["y"].mean()), prevalence),
            "event_capture_pct": 100.0 * safe_ratio(events, total_events),
            "cumulative_event_capture_pct": 100.0 * safe_ratio(cumulative, total_events),
        })
    return pd.DataFrame(rows)


def calibration_summary(y, p, bins: pd.DataFrame) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1.0 - 1e-7)
    prevalence = float(y.mean())
    gaps = bins["absolute_calibration_gap"].to_numpy()
    weights = bins["n"].to_numpy()
    logit_p = np.log(p / (1.0 - p))

    def objective(theta):
        eta = theta[0] + theta[1] * logit_p
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 1e-10 * np.sum(theta**2))

    fit = minimize(objective, np.array([0.0, 1.0]), method="BFGS")
    intercept = float(fit.x[0]) if np.all(np.isfinite(fit.x)) else None
    slope = float(fit.x[1]) if np.all(np.isfinite(fit.x)) else None
    brier = float(brier_score_loss(y, p))
    null_brier = prevalence * (1.0 - prevalence)
    return {
        "ece_equal_frequency_10_bins": float(np.average(gaps, weights=weights)),
        "mce_equal_frequency_10_bins": float(np.max(gaps)),
        "calibration_intercept_logit": intercept,
        "calibration_slope": slope,
        "mean_predicted_probability": float(p.mean()),
        "observed_positive_rate": prevalence,
        "mean_prediction_minus_observed_rate": float(p.mean() - prevalence),
        "brier_score": brier,
        "brier_skill_vs_prevalence_baseline": float(1.0 - brier / null_brier) if null_brier else None,
        "log_loss": float(log_loss(y, p)),
        "calibration_fit_optimizer_success": bool(fit.success),
    }


def ranking_metrics(y, p) -> dict:
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    deciles = risk_deciles(y, p, repeat=0)
    top1 = deciles.loc[deciles["risk_decile"] == 1]
    top2 = deciles.loc[deciles["risk_decile"].isin([1, 2])]
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
        "top_decile_lift": float(top1.iloc[0]["lift_vs_development_prevalence"]),
        "top_decile_event_capture_pct": float(top1.iloc[0]["event_capture_pct"]),
        "top_two_deciles_event_capture_pct": float(top2["event_capture_pct"].sum()),
    }


def best_f1_threshold(y, p) -> tuple[float, float]:
    """Choose a diagnostic threshold using only the supplied calibration subset."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(y, dtype=int), np.asarray(p))
    if len(thresholds) == 0:
        return 0.5, 0.0
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2.0 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    idx = int(np.argmax(f1))
    return float(thresholds[idx]), float(f1[idx])


def binary_operating_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(p, dtype=float) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "n": int(len(y)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "false_positive_rate": safe_ratio(fp, fp + tn),
        "false_negative_rate": safe_ratio(fn, fn + tp),
        "specificity": safe_ratio(tn, tn + fp),
        "positive_prediction_rate": float(pred.mean()),
    }


def cross_fitted_thresholds(y, p, fold_ids, repeat: int):
    """Select threshold on the other folds' OOF predictions; assess on omitted fold."""
    y, p, fold_ids = np.asarray(y, dtype=int), np.asarray(p, dtype=float), np.asarray(fold_ids, dtype=int)
    crossfit_pred = np.zeros(len(y), dtype=bool)
    rows = []
    for fold in sorted(np.unique(fold_ids)):
        valid = fold_ids == fold
        threshold, train_f1 = best_f1_threshold(y[~valid], p[~valid])
        crossfit_pred[valid] = p[valid] >= threshold
        rows.append({
            "repeat": repeat, "fold": int(fold),
            "threshold_selection_n": int((~valid).sum()),
            "threshold_test_n": int(valid.sum()),
            "threshold_train_f1_diagnostic": float(train_f1),
            **binary_operating_metrics(y[valid], p[valid], threshold),
        })
    tn, fp, fn, tp = confusion_matrix(y, crossfit_pred, labels=[0, 1]).ravel()
    crossfit_summary = {
        "threshold_rule": "per-fold F1 threshold selected from the other two folds",
        "n": int(len(y)), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "f1": float(f1_score(y, crossfit_pred, zero_division=0)),
        "precision": float(precision_score(y, crossfit_pred, zero_division=0)),
        "recall": float(recall_score(y, crossfit_pred, zero_division=0)),
        "false_positive_rate": safe_ratio(fp, fp + tn),
        "false_negative_rate": safe_ratio(fn, fn + tp),
        "specificity": safe_ratio(tn, tn + fp),
        "positive_prediction_rate": float(crossfit_pred.mean()),
    }
    return pd.DataFrame(rows), crossfit_pred, binary_operating_metrics(y, p, 0.5), crossfit_summary


def subgroup_report(frame, y, p, threshold_pred) -> pd.DataFrame:
    y, p, threshold_pred = np.asarray(y, dtype=int), np.asarray(p, dtype=float), np.asarray(threshold_pred, dtype=bool)
    rows = []
    for field in AUDIT_FIELDS:
        if field not in frame.columns:
            continue
        values = frame[field].astype("string").fillna("Missing").astype(str).to_numpy()
        for group_name in sorted(pd.unique(values)):
            mask = values == group_name
            gy, gp, gpred = y[mask], p[mask], threshold_pred[mask]
            n, events = int(mask.sum()), int(gy.sum())
            tn, fp, fn, tp = confusion_matrix(gy, gpred, labels=[0, 1]).ravel()
            bins = equal_frequency_bins(gy, gp) if n >= 100 else pd.DataFrame()
            ece = float(np.average(bins["absolute_calibration_gap"], weights=bins["n"])) if not bins.empty else None
            has_both = len(np.unique(gy)) == 2
            rows.append({
                "feature": field, "group": group_name, "n": n, "events": events,
                "positive_rate": float(gy.mean()),
                "mean_predicted_probability": float(gp.mean()),
                "mean_prediction_minus_observed_rate": float(gp.mean() - gy.mean()),
                "brier": float(brier_score_loss(gy, gp)), "ece_equal_frequency": ece,
                "pr_auc": float(average_precision_score(gy, gp)) if has_both else None,
                "roc_auc": float(roc_auc_score(gy, gp)) if has_both else None,
                "f1_at_cross_fitted_threshold": float(f1_score(gy, gpred, zero_division=0)),
                "precision_at_cross_fitted_threshold": float(precision_score(gy, gpred, zero_division=0)),
                "recall_at_cross_fitted_threshold": float(recall_score(gy, gpred, zero_division=0)),
                "false_positive_rate_at_cross_fitted_threshold": safe_ratio(fp, fp + tn),
                "false_negative_rate_at_cross_fitted_threshold": safe_ratio(fn, fn + tp),
                "positive_prediction_rate_at_cross_fitted_threshold": float(gpred.mean()),
                "small_sample_caution": bool(n < MIN_SUBGROUP_N),
            })
    return pd.DataFrame(rows)


def pairwise_rank_stability(prediction_matrix, row_mask=None) -> dict:
    matrix = np.asarray(prediction_matrix, dtype=float)
    if row_mask is not None:
        matrix = matrix[np.asarray(row_mask, dtype=bool)]
    n = matrix.shape[0]
    if n < 3 or matrix.shape[1] < 2:
        return {"n": int(n), "mean_spearman": None, "mean_top10_overlap_pct_of_top10": None,
                "mean_top10_jaccard": None}
    correlations, overlaps, jaccards = [], [], []
    k = max(1, int(np.ceil(0.10 * n)))
    top_sets = [set(np.argpartition(matrix[:, col], -k)[-k:].tolist())
                for col in range(matrix.shape[1])]
    for i in range(matrix.shape[1]):
        for j in range(i + 1, matrix.shape[1]):
            corr = spearmanr(matrix[:, i], matrix[:, j]).statistic
            if np.isfinite(corr):
                correlations.append(float(corr))
            intersection = len(top_sets[i] & top_sets[j])
            union = len(top_sets[i] | top_sets[j])
            overlaps.append(100.0 * intersection / k)
            jaccards.append(intersection / union if union else 1.0)
    return {
        "n": int(n),
        "mean_spearman": float(np.mean(correlations)) if correlations else None,
        "min_spearman": float(np.min(correlations)) if correlations else None,
        "mean_top10_overlap_pct_of_top10": float(np.mean(overlaps)) if overlaps else None,
        "mean_top10_jaccard": float(np.mean(jaccards)) if jaccards else None,
        "interpretation": "OOF ranking sensitivity to split assignment; not temporal or population stability.",
    }


def write_parquet(frame, path: Path):
    frame.to_parquet(path, index=False, compression="zstd")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_artifact(s3, path: Path, key: str) -> dict:
    s3.upload_file(str(path), BUCKET, key)
    stored_size = int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"])
    if stored_size != path.stat().st_size:
        raise RuntimeError(f"R2 object size verification failed: {key}")
    rows = int(len(pd.read_parquet(path))) if path.suffix == ".parquet" else None
    return {"file": path.name, "r2_key": key, "rows": rows,
            "size_bytes": int(path.stat().st_size), "sha256": sha256_file(path)}


def main():
    s3 = phase2.get_s3()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    params = phase2.CONFIGS[SELECTED_CONFIG]
    with tempfile.TemporaryDirectory(prefix="home-credit-phase3-") as tmp:
        root = Path(tmp)
        source = root / "features_train.parquet"
        s3.head_object(Bucket=BUCKET, Key=TRAIN_KEY)
        s3.download_file(BUCKET, TRAIN_KEY, str(source))
        train = pd.read_parquet(source)
        if "TARGET" not in train or "SK_ID_CURR" not in train:
            raise ValueError("Training features must contain TARGET and SK_ID_CURR.")
        if train["SK_ID_CURR"].isna().any() or train["SK_ID_CURR"].duplicated().any():
            raise ValueError("Applicant IDs must be complete and unique.")
        if train["TARGET"].isna().any() or set(train["TARGET"].unique()) != {0, 1}:
            raise ValueError("TARGET must be complete and binary.")

        y_all = train.pop("TARGET").astype("int8").reset_index(drop=True)
        ids_all = train.pop("SK_ID_CURR").astype("int64").reset_index(drop=True)
        x_all, infinity_counts = phase2.replace_infinite_values(train.reset_index(drop=True))
        dev_idx, prior_holdout_idx = phase2.phase2_development_indices(y_all)
        x = x_all.iloc[dev_idx].reset_index(drop=True)
        y = y_all.iloc[dev_idx].reset_index(drop=True)
        ids = ids_all.iloc[dev_idx].reset_index(drop=True)
        repeat_metric_rows, fold_metric_rows = [], []
        threshold_frames, calibration_frames, decile_frames = [], [], []
        threshold_summary_rows = []
        repeat_vectors, threshold_predictions = [], {}
        prediction_frame = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y})

        for repeat, seed in enumerate(REPEAT_SEEDS, start=1):
            splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            oof = np.full(len(y), np.nan, dtype="float64")
            fold_ids = np.full(len(y), -1, dtype="int8")
            for fold, (tr_idx, va_idx) in enumerate(splitter.split(x, y), start=1):
                model = phase2.build_pipeline(x.iloc[tr_idx], params, seed=seed + fold)
                model.fit(x.iloc[tr_idx], y.iloc[tr_idx])
                p = model.predict_proba(x.iloc[va_idx])[:, 1]
                oof[va_idx], fold_ids[va_idx] = p, fold
                row = {"repeat": repeat, "fold": fold, "n": int(len(va_idx)),
                       **phase2.probability_metrics(y.iloc[va_idx], p)}
                fold_metric_rows.append(row)
                print("PHASE3_FOLD", json.dumps(row, sort_keys=True))
            if not np.isfinite(oof).all() or (fold_ids < 1).any():
                raise RuntimeError(f"Repeat {repeat} produced incomplete OOF predictions.")

            repeat_vectors.append(oof.copy())
            prediction_frame[f"oof_probability_repeat_{repeat}"] = oof
            prediction_frame[f"fold_repeat_{repeat}"] = fold_ids
            metrics = ranking_metrics(y.to_numpy(), oof)
            repeat_metric_rows.append({"repeat": repeat, "seed": seed, **metrics})
            bins = equal_frequency_bins(y.to_numpy(), oof)
            bins.insert(0, "repeat", repeat)
            calibration_frames.append(bins)
            decile_frames.append(risk_deciles(y.to_numpy(), oof, repeat))
            thresholds, crossfit_pred, fixed, crossfit = cross_fitted_thresholds(
                y.to_numpy(), oof, fold_ids, repeat
            )
            threshold_frames.append(thresholds)
            threshold_predictions[repeat] = crossfit_pred
            threshold_summary_rows.append({"repeat": repeat, "fixed_0_5": fixed, "cross_fitted": crossfit})
            print("PHASE3_REPEAT", json.dumps(repeat_metric_rows[-1], sort_keys=True))
            print("PHASE3_THRESHOLD", json.dumps({
                "repeat": repeat, "fixed_0_5": fixed, "cross_fitted": crossfit,
                "fold_thresholds": thresholds.to_dict(orient="records"),
            }, sort_keys=True))

        prediction_matrix = np.column_stack(repeat_vectors)
        repeat_metrics = pd.DataFrame(repeat_metric_rows)
        fold_metrics = pd.DataFrame(fold_metric_rows)
        calibration = pd.concat(calibration_frames, ignore_index=True)
        deciles = pd.concat(decile_frames, ignore_index=True)
        thresholds = pd.concat(threshold_frames, ignore_index=True)
        calibration_by_repeat = {}
        for repeat in range(1, len(REPEAT_SEEDS) + 1):
            bins = calibration.loc[calibration["repeat"] == repeat].drop(columns=["repeat"])
            calibration_by_repeat[str(repeat)] = calibration_summary(
                y.to_numpy(), prediction_matrix[:, repeat - 1], bins
            )

        subgroup = subgroup_report(x, y.to_numpy(), prediction_matrix[:, 0], threshold_predictions[1])
        subgroup_stability_rows = []
        for field in AUDIT_FIELDS:
            if field not in x.columns:
                continue
            values = x[field].astype("string").fillna("Missing").astype(str).to_numpy()
            for group_name in sorted(pd.unique(values)):
                mask = values == group_name
                if int(mask.sum()) >= MIN_SUBGROUP_N:
                    subgroup_stability_rows.append({
                        "feature": field, "group": group_name,
                        **pairwise_rank_stability(prediction_matrix, mask),
                    })
        subgroup_stability = pd.DataFrame(subgroup_stability_rows)

        repeat_summary = {}
        for metric in ("pr_auc", "roc_auc", "brier", "log_loss", "top_decile_lift",
                       "top_decile_event_capture_pct", "top_two_deciles_event_capture_pct"):
            values = repeat_metrics[metric].to_numpy(dtype=float)
            repeat_summary[metric] = {
                "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
                "min": float(np.min(values)), "max": float(np.max(values)),
            }
        stability = pairwise_rank_stability(prediction_matrix)
        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "3 — repeated OOF validation, calibration, ranking stability and threshold cross-fitting",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "train_r2_key": TRAIN_KEY, "phase2_reference_run_id": "20261203T155807Z",
                "frozen_configuration": SELECTED_CONFIG,
                "parameters": {**phase2.BASE_PARAMS, **params},
            },
            "protocol": {
                "method": "3 repetitions of 3-fold stratified OOF using a frozen Phase 2 LightGBM specification",
                "repeat_seeds": list(REPEAT_SEEDS), "phase1_holdout_fraction": 0.20,
                "phase1_holdout_random_state": PHASE1_HOLDOUT_SEED,
                "phase1_holdout_rows_excluded": int(len(prior_holdout_idx)),
                "phase1_holdout_used_in_phase3": False, "kaggle_test_used": False,
                "phase3_parameter_search": False,
                "configuration_was_selected_on_same_development_pool_in_phase2": True,
                "phase3_is_independent_confirmation": False,
                "threshold_method": "Each fold threshold is selected on the other two folds' OOF scores and labels, then evaluated on the omitted fold.",
                "calibration_method": "Ten equal-frequency reliability bins with Wilson 95% intervals; calibration slope/intercept are descriptive OOF diagnostics only.",
                "risk_decile_definition": "Decile 1 is the highest predicted-risk 10%; decile 10 is the lowest.",
            },
            "data": {
                "labelled_rows_total": int(len(y_all)), "phase3_development_rows": int(len(y)),
                "phase1_holdout_rows_excluded": int(len(prior_holdout_idx)),
                "feature_count": int(x.shape[1]), "positive_rate_development": float(y.mean()),
                "infinite_values_converted_to_missing": int(sum(infinity_counts.values())),
            },
            "repeat_metrics": repeat_metric_rows,
            "repeat_metric_summary": repeat_summary,
            "calibration_summary_by_repeat": calibration_by_repeat,
            "ranking_stability_across_repeats": stability,
            "threshold_validation": {
                "summary_by_repeat": threshold_summary_rows,
                "cross_fitted_fold_results": thresholds.to_dict(orient="records"),
                "note": "Diagnostic operating points only; not a lending policy, cost-optimal threshold or fairness conclusion.",
            },
            "subgroup_audit": {
                "fields": [f for f in AUDIT_FIELDS if f in x.columns],
                "metrics_use_repeat_1_oof_scores": True,
                "threshold_predictions_use_repeat_1_cross_fitted_thresholds": True,
                "minimum_group_size_for_stability": MIN_SUBGROUP_N,
                "interpretation": "Raw differences can reflect prevalence, sample size, measurement and label mechanisms. These are descriptive, not a legal fairness assessment.",
            },
            "limitations": [
                "The Phase 2 configuration was selected using OOF metrics from this same development pool; Phase 3 repeats measure split sensitivity, not independent confirmation of the selected winner.",
                "The previously evaluated Phase 1 holdout is excluded but is not a fresh independent test set.",
                "Repeated OOF results are development diagnostics, not external or temporal validation.",
                "The Kaggle test set is unlabelled and was not used for evaluation.",
                "TARGET is the dataset-defined payment-difficulties outcome, not a guaranteed future default.",
                "The F1 threshold is diagnostic and must not be treated as a lending policy.",
                "Independent evaluation requires newly sourced labelled data with a compatible outcome definition and a frozen model/threshold before evaluation.",
            ],
        }

        outputs = {
            "repeated_oof_predictions.parquet": prediction_frame,
            "fold_metrics.parquet": fold_metrics,
            "repeat_metrics.parquet": repeat_metrics,
            "calibration_bins.parquet": calibration,
            "risk_deciles.parquet": deciles,
            "threshold_crossfit.parquet": thresholds,
            "subgroup_metrics.parquet": subgroup,
            "subgroup_ranking_stability.parquet": subgroup_stability,
        }
        artifact_metadata = {}
        for filename, frame in outputs.items():
            path = root / filename
            write_parquet(frame, path)
            key = f"phase3/validation/runs/{run_id}/{filename}"
            artifact_metadata[filename] = upload_artifact(s3, path, key)
            latest_key = f"phase3/validation/latest/{filename}"
            upload_artifact(s3, path, latest_key)
            print("PHASE3_R2_OK", key, path.stat().st_size)
            print("PHASE3_R2_LATEST_OK", latest_key, path.stat().st_size)

        report["artifacts"] = artifact_metadata
        report_path = root / "phase3_validation_report.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        for key in (
            f"phase3/validation/runs/{run_id}/phase3_validation_report.json",
            "phase3/validation/latest/phase3_validation_report.json",
        ):
            s3.upload_file(str(report_path), BUCKET, key, ExtraArgs={"ContentType": "application/json"})
            size = int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"])
            if size != report_path.stat().st_size:
                raise RuntimeError(f"R2 report verification failed: {key}")
            print("PHASE3_R2_OK", key, size)
        print("PHASE3_SUCCESS", run_id)
        print("PHASE3_SUMMARY", json.dumps({
            "repeat_metric_summary": repeat_summary,
            "ranking_stability": stability,
            "calibration_summary_by_repeat": calibration_by_repeat,
            "threshold_rows": int(len(thresholds)),
            "subgroup_rows": int(len(subgroup)),
        }, sort_keys=True))


if __name__ == "__main__":
    main()
