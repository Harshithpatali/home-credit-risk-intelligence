# Phase 3 — Model validation protocol

## Purpose

Phase 3 evaluates the frozen Phase 2 shallow_trees LightGBM specification. It is a validation and diagnostics stage, not another hyperparameter search and not a production lending-policy approval.

## Data and split integrity

- Source: features/latest/features_train.parquet in the private R2 bucket.
- Recreate the original Phase 1 stratified 80/20 split using random_state=42.
- Exclude all 61,503 rows from the old 20% holdout. That holdout was already evaluated in earlier experiments; it must not be relabelled as a fresh independent test.
- On the remaining 80% development pool, generate three repetitions of stratified three-fold out-of-fold predictions using fixed LightGBM parameters. The shallow_trees specification was selected in Phase 2 using OOF results from this same development pool. Phase 3 therefore measures split sensitivity and stability; it is not an independent confirmation of the previously selected winner and may retain selection optimism.
- Never read Kaggle test labels. The Kaggle test set is unlabelled.

## Calibration

For each repeat, report Brier score, log loss, equal-frequency-bin ECE/MCE, calibration intercept and slope. Export ten-bin reliability tables with sample sizes, observed event rates and Wilson 95% confidence intervals.

These are descriptive OOF diagnostics. Do not fit a calibrator and report calibration performance on the same rows used to fit it. Any future calibration model must be fitted within a separate calibration partition or nested cross-validation, then evaluated on a distinct validation partition.

## Risk ranking

Define risk decile 1 as the top 10% of predicted risk. Report decile size, event count, mean predicted probability, observed event rate, lift versus development prevalence, event capture and cumulative event capture.

Measure rank stability across the three repeated OOF score vectors using Spearman rank correlation and top-decile overlap/Jaccard. Also report stability by sufficiently large applicant segments. This measures split sensitivity, not time or population stability.

## Threshold validation

For each OOF fold, select the F1-maximizing diagnostic threshold on the other two folds' OOF predictions and labels, then evaluate it on the omitted fold. Compare it with a fixed 0.5 threshold. Report precision, recall, F1, false-positive rate, false-negative rate and predicted-positive share.

This cross-fitting reduces direct threshold-selection optimism. It does not establish an economically optimal, fair, legally compliant or deployable lending threshold. Threshold selection for a real use case requires explicit decision costs, constraints, calibration and independent evaluation.

## Subgroup diagnostics

Report outcome prevalence, mean predicted score, calibration gap, Brier score, ECE, PR-AUC, ROC-AUC, and threshold-based error/selection rates for contract type, income type, organization type, gender and education type.

Small groups must be flagged. Differences can reflect different base rates, sample sizes, label mechanisms, measurement, or model errors. These descriptive statistics are not a legal fairness assessment and should not be used to infer causality or justify adverse action.

## What qualifies as independent evaluation?

The existing Home Credit application-train table has 307,511 labelled examples; its original 20% holdout was used in prior model evaluation and is not fresh. The 48,744-row Kaggle test set has no public target labels. Phase 3 repeated OOF validation therefore remains development evidence.

A genuinely independent evaluation requires a newly sourced, appropriately licensed labelled sample whose outcome definition matches the Home Credit TARGET meaning. Ideally, obtain a later application cohort with a fixed observation window and verified outcome maturity. Freeze features, preprocessing, model parameters and any operating threshold before opening its labels. Verify that every feature was available at the decision timestamp, applicants do not leak across partitions, and the target window is complete.

Until such data exists, do not claim future-cohort generalization, production readiness, or a fresh holdout score. The label is the dataset-defined payment-difficulties outcome, not a guarantee of future default.
