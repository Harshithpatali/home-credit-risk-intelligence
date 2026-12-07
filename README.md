# Home Credit Risk Intelligence

A reproducible credit-risk modelling research project built around the Home Credit Default Risk dataset. Raw data and experiment artifacts remain in a private Cloudflare R2 bucket. The Streamlit dashboard performs local inference from a small, reviewed model bundle stored in this repository.

## Current architecture

1. Ingest the original Home Credit tables, preserve source files and audit source integrity and relationships.
2. Build customer-level historical aggregates for exploratory analysis, with an explicit warning that their application-time availability is not proven.
3. Build the active model from application-table fields only. Historical aggregates are excluded from the deployed scorer until point-in-time lineage can be established.
4. Compare LightGBM configurations, native-categorical CatBoost, class weighting, feature-family ablations and cross-fitted sigmoid calibration on matched repeated stratified folds.
5. Publish an application-only portfolio inference bundle and evidence report to R2, then download the verified bundle into the Streamlit repository artifacts.
6. Serve single-applicant and batch scoring from Streamlit Community Cloud. No FastAPI or Render service is required for the dashboard.

The Streamlit app is `dashboard/app.py`. It loads `artifacts/home_credit_inference_bundle.joblib` and the matching `artifacts/phase6_clean_application_benchmark_report.json`. The active bundle may contain either a LightGBM pipeline or a CatBoost classifier. Scoring does not access R2 or call an external prediction API.

## Identifier-leak correction

The history-table mapping previously selected the parent applicant key and the child table applicant key together. DuckDB renamed duplicate fields such as `SK_ID_CURR` to `SK_ID_CURR_1`; the numeric aggregation code then treated those keys as measurements.

The corrected feature builder:
- excludes the duplicate child `SK_ID_CURR` along with each history table relationship key when constructing customer views;
- excludes exact applicant and relationship IDs, including DuckDB numeric collision suffixes, from numeric aggregations;
- rejects identifier-derived aggregate names before publishing a feature table;
- records the application feature schema, historical aggregate schema and excluded identifier columns in the feature manifest;
- runs regression tests before touching the R2 feature objects.

`DAYS_ID_PUBLISH` is retained: the exclusion is specific to actual identifier keys and their collision variants, not every feature whose name contains `ID`.

The reviewed cleaning policy also governs the application employment sentinel: in the derived model input, `DAYS_EMPLOYED=365243` becomes missing and `DAYS_EMPLOYED_ANOMALY` preserves the sentinel indicator. Raw source tables and R2 Parquet are not rewritten by this modelling transformation. The same helper is used for training, single scoring and batch scoring.

The feature-engineering workflow rebuilds `features/latest/features_train.parquet`, `features/latest/features_test.parquet` and `features/latest/feature_manifest.json` after the corrected code is pushed. Raw source objects are not modified.

## Phase 6 — clean application-only challenger benchmark

The active model deliberately avoids historical aggregate features because the available 2018 Home Credit source does not prove that each historical record existed before the application decision. This reduces the feature set but removes an unresolved timing dependency from the scorer.

The benchmark uses only the application feature names declared by the feature manifest and reconstructs four ratios when source columns exist:
- `CREDIT_TO_INCOME`
- `ANNUITY_TO_INCOME`
- `CREDIT_TO_ANNUITY`
- `GOODS_TO_CREDIT`

The benchmark compares:
- fold-local feature-quality sensitivities: remove features with at least 99.5% missingness, or remove constants plus features with at least 98% missingness and at most three observed values. Each filter is fitted using only that fold's training rows;- LightGBM with a shallow regularized configuration;
- stronger LightGBM regularization;
- a higher-capacity LightGBM configuration;
- LightGBM with balanced class weights;
- LightGBM feature-family ablations removing external source scores, derived ratios, or sensitive-adjacent/proxy fields;
- CatBoost with native categorical handling.

All candidates use the same three repeats of three-fold stratified out-of-fold evaluation on the reconstructed Phase 1 development pool. The previously evaluated Phase 1 20% holdout is excluded from candidate comparison. Reports include PR-AUC, ROC-AUC, Brier score, log loss, cross-fitted sigmoid calibration, and precision/recall/lift at 1%, 5%, 10% and 20% review capacity.

The development-best candidate is selected only from the predeclared full-feature LightGBM configurations and the full-feature CatBoost challenger. Feature-family ablations, proxy-adjacent field removals and missingness-filter sensitivities remain diagnostic-only; they cannot automatically change the scorer's feature policy. The report separately records the highest-scoring diagnostic candidate to support human review.

The selected full-feature model is refitted on labelled training rows only after comparison and written as a portfolio inference bundle. This is not external validation or temporal validation. The sigmoid calibrator transfer from OOF predictions to the full-data refit is approximate and is documented in the bundle and report.

Phase 6 outputs:
- `phase6/clean-application-benchmark/latest/application_only_inference_bundle.joblib`
- `phase6/clean-application-benchmark/latest/phase6_clean_application_benchmark_report.json`

The compact report and bundle are committed to `artifacts/` for the dashboard. The bundle records its model type, ordered feature schema, categorical fields, ratio features, source checksum, calibration method and validation limitations.

## Validation and responsible-use status

**Temporal and independent external validation remain blocked.** The current 2018 source does not supply a verified application decision timestamp, historical aggregates are not proven point-in-time safe, and there is no approved independent cohort with a compatible matured target. Application-table-only scoring avoids the historical tables, but individual application fields have not received a separate timestamp audit. Do not call this temporal validation.

The Kaggle test split has no labels. A prediction on it is not a measured test result. Phase 3/4 nested and repeated stratified validation are development-only diagnostics; the Phase 1 random holdout was previously inspected and is not a fresh final test.

Feature-family ablations involving sensitive-adjacent or proxy fields are descriptive research diagnostics. They do not establish fairness, absence of bias, legal compliance or the appropriateness of removing fields. Do not automatically discard fields because an ablation metric changes.

This is a portfolio research demonstration, not a credit-underwriting system. Do not use scores to make real lending, eligibility, pricing or adverse-action decisions. No 0/1 predicted class label or lending decision threshold is exposed.

## Analytics dashboards

The Streamlit workbench includes:
- **SQL EDA Dashboard:** source row counts, target prevalence, feature missingness, target-conditioned standardized mean differences and categorical default-rate profiles;
- **Python Data Cleaning & Quality:** source-table profiles, missingness, distribution diagnostics, duplicate checks, sentinel candidates, domain rules, foreign-key checks and source-integrity evidence;
- **Model Metrics & Graphs:** historical Phase 2F development results and the Phase 6 application-only LightGBM/CatBoost challenger comparison.

The analytics dashboards read compact reviewed snapshots under `artifacts/analytics/`; they do not download the full raw dataset into Streamlit.

## Batch scoring behavior

- The Batch scoring input schema is generated from the active bundle. It is application-only and may change as the winning candidate feature set changes; do not assume a fixed 460-feature schema.
- `SK_ID_CURR` is metadata used to identify applicants and is never a model input.
- Missing required columns and unexpected extra columns are rejected for batch scoring. Genuine null values inside existing feature columns are handled by the fitted model preprocessing.
- One table contains every uploaded applicant, sorted by predicted probability. **Download ALL N scored applicants (CSV)** verifies its exported row count against the original upload.
- Results contain customer ID, numeric predicted probability, absolute display band and upload-relative group. The bands are illustrative labels, not validated operating thresholds.
- The model does not estimate applicant-level uncertainty or confidence intervals. No confidence proxy is displayed.
- Observed `TARGET` and predicted 0/1 class labels are not included in results.

## Deploy to Streamlit Community Cloud

1. Create a Streamlit app from this GitHub repository.
2. Set **Main file path** to `dashboard/app.py`.
3. Use `dashboard/requirements.txt`; it includes the active LightGBM and CatBoost inference dependencies.
4. The Phase 6 workflow publishes the application-only bundle and report, and the Streamlit bundle workflow copies the verified files into `artifacts/`.
5. The sidebar shows the dashboard build identifier, model type, model version, feature count and calibration state.

No R2 credentials or API URL are needed in Streamlit secrets. Only use joblib artifacts produced by the trusted repository workflow; joblib/pickle loading can execute code.

## Cloudflare R2 and GitHub Actions

R2 stores raw and processed data, engineered Parquet, model experiment outputs and versioned reports. Keep the bucket private and keep credentials, applicant records and raw datasets out of GitHub.

Relevant workflows:
- **R2 Verification and Feature Engineering:** runs feature-key regression tests, then rebuilds customer-level features;
- **Home Credit — Phase 6 Clean Application Benchmark:** runs after successful feature engineering, compares candidates and publishes an application-only bundle plus report;
- **Publish audited Streamlit inference bundle:** downloads and validates the latest Phase 6 bundle and copies it to repository artifacts;
- **Create 30-row Home Credit batch scoring sample:** regenerates the input and prediction example against the active model schema;
- **CI:** compiles source files and runs the unit/regression suite.

Check each workflow actual conclusion and artifact verification. A skipped or in-progress workflow is not a successful modelling run.
