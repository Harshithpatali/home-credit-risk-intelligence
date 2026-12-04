# Phase 4 — Nested threshold validation and independent cohort readiness

## 1. Correct nested threshold evaluation

Phase 3 selected thresholds using OOF predictions from models whose training folds could include the fold later treated as the threshold evaluation fold. Phase 4 fixes this with outer and inner CV.

For each outer fold, repeated inner OOF predictions are generated entirely inside the outer training rows: three deterministic inner-CV seeds, each using three stratified folds. Each applicant contributes one held-out probability per repeat; the three held-out probabilities are averaged before fitting sigmoid calibration and the F1 diagnostic threshold. Outer-validation predictions average all nine inner-fold models (three seeds × three folds), each trained only inside the outer training rows. Outer labels are used only for performance evaluation. Threshold and calibration fitting never sees the outer validation labels.

The report compares fixed 0.5 with the nested threshold and reports precision, recall, F1, FPR, FNR and Wilson 95% intervals. This remains development evidence: Phase 2 selected the model configuration on this same development pool, and the original Phase 1 holdout was previously evaluated.

## 2. Existing Phase 3 subgroup review

The run reads the actual 76-row Phase 3 subgroup_metrics Parquet artifact, ranks all groups by absolute calibration gap, false-negative rate, false-positive rate and Brier score, and preserves the complete table. New nested subgroup estimates are calculated from outer-fold predictions with Wilson intervals for event prevalence, precision, recall, FPR and FNR. Subgroup-to-overall FPR/FNR ratios use the same per-applicant majority-vote nested decisions for both numerator and denominator; the separately frozen-threshold operating metrics are not mixed into this comparison.

These are descriptive risk diagnostics, not a legal fair-lending determination. Differences can reflect base rates, group size, historical selection, target/measurement processes and model errors. They must not be used to justify adverse action or imply causality.

## 3. Calibration and risk-decile tables

The actual 30-row Phase 3 calibration table is preserved with its existing Wilson intervals and ranked by absolute calibration gap. The actual 30-row Phase 3 risk-decile table is preserved and augmented with Wilson 95% intervals for each observed event rate. New nested calibration bins and risk deciles are also exported with intervals.

Repeated outer and inner splits contain the same applicants; do not pool their counts as independent observations. Report per-repeat intervals and ranges instead.

## 4. Frozen model and threshold

The run freezes the Phase 2 selected configuration and constructs a development-only nine-member ensemble (three inner-CV seeds × three folds). Each outer-validation prediction in nested CV also averages nine model probabilities, so the frozen scorer and evaluated outer predictions use the same ensemble size and arithmetic-mean aggregation. Within each outer training fold, calibration and threshold fitting use repeated inner OOF scores: one held-out probability per applicant per seed, averaged across the three seeds. The frozen model members use a predeclared fold-1 partition template on the full development pool; repeat-indexed seed offsets ensure distinct deterministic model seeds across all nine members. The final refit partitions differ from outer-fold training partitions, but member count, fold training rule and scoring aggregation are aligned. The previously evaluated 20% holdout is excluded from every member fit. The ensemble, scorer and manifest are stored under phase4/frozen/.

The threshold is a diagnostic operating point, not an approved lending policy. It must not change after external cohort labels are opened. Phase 2 configuration selection still used this development pool, so this phase does not eliminate earlier selection optimism.

## 5. Independent cohort availability and compatibility

The public Home Credit competition test table has no target labels. The existing labelled application_train table is the same historical cohort used in development and earlier evaluation; it is not independent.

A public alternative such as Kaggle Give Me Some Credit has a different target: serious delinquency (90+ days past due) within two years, and a much smaller feature set. It is not a drop-in evaluation cohort for Home Credit TARGET or the frozen 456-feature scorer. Using it would be a separate transferability study with a harmonized feature set, not direct external validation.

This run does not claim that a compatible new cohort has been obtained. The next valid source is a later, licensed application cohort with:
- applicants not present in the original Home Credit data;
- the same documented target meaning and matured observation window;
- all 456 frozen features built by the identical feature pipeline;
- documented source, access basis/license, cohort dates, target window and label maturity;
- proof that all features were available at application time.

## 6. External cohort manifest

The JSON sidecar must include source_name, source_documentation_uri, license_or_access_basis, cohort_start_date, cohort_end_date, target_name=TARGET, target_definition, target_observation_window, target_maturity_confirmed=true, features_available_at_application=true, feature_pipeline_version, independent_of_home_credit_train=true, and reviewed_for_target_compatibility=true.

These fields are evidence requirements, not proof by themselves. The manual external-evaluation workflow refuses incompatible targets, immature labels, feature-schema mismatch, duplicate/overlapping applicant IDs, or an unverified frozen scorer checksum. It performs no training, recalibration or threshold selection. The evaluator requires the ensemble scorer format and refuses legacy single-model scorers.
