# Home Credit Risk Intelligence — modelling and deployment

## Active model contract

The active Streamlit scorer is the Phase 6 application-only portfolio model. It is not the older Phase 2F 460-feature model. Its ordered feature schema is versioned inside `artifacts/home_credit_inference_bundle.joblib`; its matching evidence is `artifacts/phase6_clean_application_benchmark_report.json`.

The scorer can be LightGBM or CatBoost. The bundle records `model_type`, `candidate`, `feature_columns`, `feature_count`, `categorical_columns`, `ratio_features`, `calibration_method`, `training_source_sha256`, and `point_in_time_status`. The dashboard verifies the bundle checksum and rejects identifier-derived inputs, historical aggregates, unsupported model types and any lending decision threshold.

## Feature engineering and identifier-leak correction

Historical source tables are aggregated for data exploration, but their values are not part of the active scorer until point-in-time lineage has been proved.

The history mapping must never select a duplicate child `SK_ID_CURR` alongside the parent applicant key. DuckDB can rename the second field to `SK_ID_CURR_1`, which must not enter numeric aggregates. The feature builder excludes applicant and relationship IDs, including collision suffixes, and blocks identifier-derived aggregate feature names. `DAYS_ID_PUBLISH` is not an identifier key and is not removed by this rule.

The feature manifest records the exact application-level feature schema, historical aggregate schema, excluded identifier keys, source checksums and `point_in_time_status: not_proven`. Feature engineering writes run-specific Parquet and then promotes verified outputs to `features/latest/`. Raw source objects are immutable.

The reviewed application-data cleaning policy treats `DAYS_EMPLOYED=365243` as a sentinel candidate. In the modelling view only, this value is converted to missing and a `DAYS_EMPLOYED_ANOMALY` indicator is added. The transformation is shared by training and inference, is idempotent for exported feature CSVs, and never rewrites raw source Parquet or source CSVs.

## Phase 6 model comparison

Phase 6 reads `features/latest/features_train.parquet` and `features/latest/feature_manifest.json`, selects only manifest-declared application columns, and excludes historical aggregate features. It reconstructs four application ratios only when the required source fields exist.

Candidates are compared with the same three repeats of three-fold stratified OOF splits on the reconstructed Phase 1 development pool:
- LightGBM shallow regularized baseline;
- LightGBM stronger regularization;
- LightGBM higher capacity;
- LightGBM with balanced class weights;
- LightGBM ablations without external source scores, derived ratios, or sensitive-adjacent/proxy fields;
- CatBoost with native categorical input handling.

Reported metrics include PR-AUC, ROC-AUC, Brier score, log loss, cross-fitted sigmoid calibration metrics, and precision/recall/lift at fixed review capacities. Feature ablations are descriptive predictive diagnostics, not causal feature effects and not fairness certification.

The benchmark also compares fold-local feature-quality sensitivities. The 99.5%-missingness filter and the 98%-missing/low-cardinality filter are fitted inside each training fold only; validation-fold distributions are never used to select columns. The baseline removes training-fold constants only. These are predeclared experiments, not universal data-quality rules.

The candidate with the highest mean repeated-OOF raw PR-AUC is refitted on labelled training rows after the comparison and published as an application-only portfolio bundle. The OOF-fitted sigmoid calibrator's transfer to this final refit is approximate and explicitly documented. No lending threshold or predicted class label is published.

## Validation limitations

The Home Credit 2018 source does not expose a verified application decision timestamp for each row. Historical aggregates have not been reconstructed strictly as of the decision time. Application-table-only features avoid this historical-table dependency, but their per-field availability has not received an independent timestamp audit.

The Kaggle test split is unlabelled. The prior Phase 1 random holdout was already inspected and is not a fresh final test. Phase 2/3/4/6 repeated and nested stratified validation are development diagnostics, not temporal or independent external validation. A future external evaluation requires a separate compatible cohort with fully matured labels, documented provenance and a point-in-time audited feature pipeline.

Sensitive-adjacent and proxy fields require governance review. An ablation with or without such fields does not establish fairness or justify automated removal. Do not use this research model for real lending eligibility, pricing, underwriting or adverse action.

## Streamlit deployment

1. Create the Streamlit Community Cloud app from this repository.
2. Set the main file path to `dashboard/app.py`.
3. Use `dashboard/requirements.txt`, which includes Streamlit, LightGBM, CatBoost and inference dependencies.
4. The `R2 Verification and Feature Engineering` workflow validates the corrected feature builder and rebuilds R2 features.
5. A successful feature build triggers `Home Credit — Phase 6 Clean Application Benchmark`.
6. A successful Phase 6 run publishes its bundle and report; `Publish audited Streamlit inference bundle` downloads and validates them into repository artifacts.
7. The dashboard exposes its build ID, model type, model version, feature schema size and calibration method in the sidebar.

No R2 credentials or model downloads are needed at Streamlit scoring time. Only load joblib bundles generated by the trusted workflow; never accept a user-uploaded model file.

## Batch scoring

Batch uploads must match the active bundle schema. The schema can change when a different model is selected; do not assume a static 460-feature CSV. `SK_ID_CURR` is metadata, not a model feature. Missing required columns, extra columns, duplicate identifiers and all-null applicant rows are rejected. Valid nulls within present columns are processed by the fitted model.

The dashboard displays the complete uploaded batch in one table sorted by predicted probability. CSV export checks that the exported row count equals the number of uploaded applicants. Absolute probability bands are illustrative display bands only; relative thirds only rank applicants inside the current upload. The model does not estimate applicant-level confidence intervals or uncertainty.

## R2 object layout

| Prefix | Purpose |
|---|---|
| `raw/` | Immutable source files |
| `processed/` | Audited source Parquet and integrity reports |
| `features/runs/` | Run-specific customer feature tables and manifest |
| `features/latest/` | Latest verified feature tables and manifest |
| `phase6/clean-application-benchmark/runs/` | Versioned clean-model report and scorer |
| `phase6/clean-application-benchmark/latest/` | Latest clean-model report and scorer |

Keep R2 private. Do not commit raw applicant records, data files, credentials or unrelated experiment artifacts to GitHub.
