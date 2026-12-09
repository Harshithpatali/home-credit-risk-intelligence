# Home Credit Risk Intelligence

An end-to-end credit-risk modelling and analytics portfolio project built with the **Home Credit Default Risk** competition dataset. The project covers private data ingestion, integrity verification, relational and statistical audits, Parquet processing, applicant-level feature engineering, SQL exploratory analysis, model benchmarking, probability calibration, inference-bundle validation, and an interactive Streamlit application.

> **Live application:** [Home Credit Risk Intelligence — Streamlit](https://home-credit-risk-intelligence.streamlit.app/)
>
> **Repository:** [Harshithpatali/home-credit-risk-intelligence](https://github.com/Harshithpatali/home-credit-risk-intelligence)
>
> **Dataset:** [Kaggle — Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)

This is a **portfolio research demonstration**. It is not an approved underwriting, lending, eligibility, pricing, or adverse-action system. Its probabilities must not be used to make real credit decisions.

---

## 1. Project overview

The objective is to build a reproducible data-science workflow around the Home Credit Default Risk dataset and expose the resulting research through a usable analytics and inference workbench.

The project has two connected but deliberately separate tracks:

1. **Data engineering and research:** preserve the original competition tables in private Cloudflare R2 storage, verify their integrity, create curated Parquet copies, investigate table relationships and data quality, engineer customer-level historical aggregates, and publish analytical snapshots.
2. **Active model and application:** benchmark application-only models using leakage-conscious development validation, publish a reviewed inference bundle, validate the real scoring path, and serve single-applicant and batch probability estimates through Streamlit.

A key modelling decision is that the historical aggregate tables are available for exploration and feature-engineering research, but they are **not used by the active scorer**. Their availability at each applicant's original credit-decision time has not been proven. The deployed model therefore uses only application-table features plus derived application ratios and an employment-sentinel indicator.

### Current release at a glance

| Item | Current implementation |
|---|---|
| Active model | LightGBM gradient-boosted decision trees |
| Selected candidate | `lgbm_application_all` |
| Feature scope | Application table only |
| Model inputs | 125 features |
| Batch CSV columns | 126: `SK_ID_CURR` + 125 model features |
| Probability calibration | Sigmoid (Platt-style logistic calibration) |
| Lending threshold | None; no predicted 0/1 class is exposed |
| Historical aggregates in active scorer | No |
| Inference interface | Streamlit Community Cloud |
| Raw and processed data storage | Private Cloudflare R2 bucket |
| Pipeline orchestration | GitHub Actions |


## Portfolio release snapshot (9 December 2026)

This repository intentionally separates two model tracks. They are **not interchangeable** and their metrics must never be combined:

| Track | Scope | Evidence | Current interpretation |
|---|---|---|---|
| **Phase 4 frozen baseline** | Historical full-feature pipeline; nine-member LightGBM scorer | Three repeated nested development evaluations; frozen scorer, calibration and diagnostic threshold | Reproducible historical research baseline; not the active dashboard model and not production-approved |
| **Phase 6 active dashboard scorer** | Application-only schema; 125 features | Separate LightGBM/CatBoost development benchmark and Streamlit inference bundle | Portfolio inference demonstration; all 125 active features remain NOT_VERIFIED for original decision-time availability |

**Phase 4 development metric ranges across the three reported repeats:** ROC-AUC 0.78223–0.78351, PR-AUC 0.27664–0.27820, and Brier score 0.06608–0.06617. These results belong only to the Phase 4 historical full-feature scorer. They are not Phase 6 metrics, temporal validation, independent external validation, or evidence of lending suitability. See [the frozen Phase 4 record](docs/PHASE4_FROZEN_BASELINE.md).

**Phase 6 evidence status:** 125/125 features remain NOT_VERIFIED; the dated feature review is an AI-assisted repository/public-document desk review, not human source-owner approval. No compatible independently matured external cohort has been accepted. See the [125-feature evidence review](docs/PHASE7_FEATURE_EVIDENCE_REVIEW.md), [model release gate](docs/MODEL_RELEASE_GATE.md), and [portfolio readiness note](docs/PORTFOLIO_READINESS.md).

### What the live dashboard demonstrates

- Single-applicant and batch probability scoring with explicit research-only acknowledgement while feature timing is unverified.
- Model evidence, feature schema and calibration metadata, plus downloadable scored outputs.
- Local TreeSHAP attribution where supported; attribution is not causality or an approved adverse-action reason.
- SQL EDA, data-quality evidence, calibration diagnostics, subgroup screening, and drift / out-of-distribution tools.
- A dedicated project and governance overview that distinguishes the frozen Phase 4 baseline from the active Phase 6 scorer.

The dashboard does not approve or decline applicants, set a lending threshold, or establish independent model validity. See [portfolio limitations and release boundaries](docs/PORTFOLIO_READINESS.md).

---

## 2. Architecture and end-to-end flow

### 2.1 Data ingestion, storage, and transformation

The source archive is downloaded by a GitHub Actions runner using the Kaggle CLI. The archive is extracted into temporary runner storage, checked for the expected file inventory, and uploaded to the private R2 bucket. A manifest records object keys, file sizes, ingestion time, and SHA-256 checksums.

```mermaid
flowchart TD
    A[Manual GitHub Actions ingestion] --> B[Download Kaggle competition archive]
    B --> C[Validate expected CSV inventory]
    C --> D[Extract to ephemeral runner storage]
    D --> E[Calculate file size and SHA-256]
    E --> F[(Cloudflare R2: raw/)]
    E --> G[(Cloudflare R2: metadata/ingestion_manifest.json)]
    F --> H[Download source objects to temporary audit runner]
    G --> H
    H --> I[Verify source size and SHA-256]
    I --> J[DuckDB source profiling and relationship checks]
    J --> K[Write curated Parquet with Zstandard compression]
    K --> L[(R2: processed/*.parquet)]
    J --> M[(R2: processed/runs and processed/latest reports)]
    L --> N[Verify processed manifest and source Parquet checksums]
    N --> O[DuckDB applicant-level feature engineering]
    O --> P[(R2: features/runs/<run-id>/)]
    O --> Q[(R2: features/latest/)]
    Q --> R[SQL EDA and risk-profile analysis]
    R --> S[(R2: analysis/latest/)]
```

### 2.2 Model training, release, and Streamlit inference

The analytical feature tables contain historical aggregates. Phase 6 reads the application feature list from the feature manifest and intentionally excludes those historical aggregate columns from model fitting and scoring.

```mermaid
flowchart TD
    A[(R2: features/latest/features_train.parquet)] --> C[Read feature_manifest.json]
    B[(R2: features/latest/feature_manifest.json)] --> C
    C --> D[Select application-only source fields]
    D --> E[Apply DAYS_EMPLOYED sentinel policy]
    E --> F[Create four application ratios]
    F --> G[125-feature model matrix]
    G --> H[Repeated stratified OOF benchmark]
    H --> I[Compare eligible LightGBM and CatBoost candidates]
    I --> J[Select highest mean development raw PR-AUC]
    J --> K[Refit selected LightGBM on labelled training rows]
    H --> L[Cross-fitted sigmoid calibration]
    K --> M[Model + calibrator + schema bundle]
    L --> M
    M --> N[(R2: phase6/clean-application-benchmark/latest/)]
    N --> O[Download and validate bundle]
    O --> P[(GitHub: artifacts/)]
    P --> Q[Streamlit Community Cloud]
    Q --> R[Single applicant JSON]
    Q --> S[Batch applicant CSV]
    Q --> T[Model evidence and analytics tabs]
    R --> U[Prepared feature schema]
    S --> U
    U --> V[LightGBM predict_proba]
    V --> W[Sigmoid probability calibration]
    W --> X[Probability display and complete CSV export]
```

### 2.3 Runtime inference sequence

The deployed Streamlit process loads and caches the reviewed model bundle from the repository. It does not download raw data, read R2, or call a separate prediction API during normal scoring.

```mermaid
flowchart LR
    A[Applicant JSON or CSV] --> B[Validate rows and columns]
    B --> C[Remove ID metadata from model matrix]
    C --> D[Apply shared semantic and ratio transformations]
    D --> E[Reorder to exact 125-feature schema]
    E --> F[LightGBM predict_proba]
    F --> G[Sigmoid calibrator]
    G --> H[Probability between 0 and 1]
    H --> I[Display-only bands and batch ranking]
    I --> J[Download complete scored CSV]
```

---

## 3. Dataset and source tables

The project uses the public **Home Credit Default Risk** Kaggle competition dataset. The ingestion workflow expects the following ten CSV files:

| File | Role in the project |
|---|---|
| `application_train.csv` | Labelled applicant-level training records; contains `TARGET` |
| `application_test.csv` | Applicant-level competition test records; target labels are not supplied |
| `bureau.csv` | Previous credit bureau records |
| `bureau_balance.csv` | Monthly bureau-credit history, linked through `SK_ID_BUREAU` |
| `previous_application.csv` | Previous loan application records |
| `credit_card_balance.csv` | Credit-card account history, linked through `SK_ID_PREV` |
| `installments_payments.csv` | Historical instalment payment records, linked through `SK_ID_PREV` |
| `POS_CASH_balance.csv` | Point-of-sale and cash-loan history, linked through `SK_ID_PREV` |
| `HomeCredit_columns_description.csv` | Reference dictionary; retained as source documentation, not a modelling table |
| `sample_submission.csv` | Competition submission template; not a modelling table |

The modelling target is `TARGET`. The positive class (`TARGET = 1`) represents payment difficulties in the competition dataset. The Streamlit app reports the estimated probability of this positive class; it does not create an approval/rejection decision.

The latest Phase 6 benchmark report records:

- **307,511 labelled training rows** in `application_train`.
- **246,008 development rows** used for Phase 6 candidate comparison.
- **61,503 rows** from the previously evaluated Phase 1 random holdout excluded from Phase 6 candidate selection.
- **48,744 unlabelled test rows** in the feature-engineering build.

The Kaggle competition test data has no target labels. Scoring those rows is an inference demonstration, not a measured test-set evaluation.

---

## 4. Data storage design

### 4.1 Cloudflare R2

The private R2 bucket is named **`home-credit-risk-data`**. It uses the S3-compatible API through `boto3`. The R2 bucket is the durable location for source data, processed tables, feature datasets, and versioned pipeline reports.

| R2 prefix / object | Contents | Produced by |
|---|---|---|
| `raw/*.csv` | Original Kaggle CSV source files; never overwritten by modelling transformations | `scripts/ingest_home_credit.py` |
| `metadata/ingestion_manifest.json` | Source filenames, object keys, file sizes, SHA-256 checksums, and ingestion timestamp | Ingestion workflow |
| `audit/runs/<run-id>/` and `audit/latest/` | Source integrity and table-profile audit outputs | `scripts/audit_home_credit.py` |
| `phase1-audit/latest/` | Reviewed Phase 1 data-quality and relationship evidence used by analytics publishing | Phase 1 audit workflows |
| `processed/*.parquet` | Curated Parquet copies of the eight modelling tables | `scripts/statistical_investigation.py` |
| `processed/runs/<run-id>/reports/` and `processed/latest/reports/` | Processed manifest, investigation report, source integrity, column profile, sentinel candidates, and relationship checks | Statistical investigation workflow |
| `features/runs/<run-id>/` | Immutable run-specific engineered train/test Parquet and feature manifest | `scripts/feature_engineering.py` |
| `features/latest/` | Current engineered train/test Parquet and `feature_manifest.json` | Feature-engineering workflow |
| `analysis/latest/` | SQL EDA report, missingness profiles, target-conditioned summaries, and categorical risk profiles | `scripts/sql_eda.py` |
| `phase2/finalisation/latest/` | Earlier Phase 2F model comparison and calibration evidence used in historical analytics views | Phase 2F workflow |
| `phase6/clean-application-benchmark/runs/<run-id>/` | Run-specific Phase 6 inference bundle and benchmark report | Phase 6 workflow |
| `phase6/clean-application-benchmark/latest/` | Latest selected application-only bundle and its matching report | Phase 6 workflow |

The versioned `runs/<run-id>/` prefixes preserve run-level outputs. The `latest/` objects are stable keys for downstream workflows. The scripts verify remote object sizes and/or SHA-256 hashes before promoting or consuming the relevant artifacts.

### 4.2 Temporary processing storage

GitHub Actions runners download source objects into temporary directories for auditing, DuckDB analysis, and Parquet creation. These are ephemeral runner files; the original raw CSV files are not committed to Git. Curated Parquet, manifests, and reports are uploaded back to R2.

### 4.3 What is stored in GitHub

The GitHub repository stores source code, tests, workflow definitions, documentation, a reviewed inference bundle, model evidence, compact analytics snapshots, and small batch-scoring examples.

It does **not** store the complete raw competition dataset or the full engineered Parquet dataset. The `.gitignore` rules exclude normal CSV, ZIP, Parquet, and model-pickle outputs, with explicit allow-list exceptions for the reviewed Streamlit artifacts, compact analytics snapshots, and the small sample CSVs.

Key local repository artifacts:

| Path | Purpose |
|---|---|
| `artifacts/home_credit_inference_bundle.joblib` | Reviewed model, calibrator, ordered feature schema, and model metadata used by Streamlit |
| `artifacts/phase6_clean_application_benchmark_report.json` | Candidate comparison results, methodology, selected candidate, checksums, and limitations |
| `artifacts/phase6_inference_audit.json` | Post-publish inference smoke-test and feature-importance evidence |
| `artifacts/analytics/` | Compact JSON/CSV snapshots for the SQL EDA and data-quality dashboard tabs |
| `data/home_credit_batch_scoring_30.csv` | Small, populated 30-row sample generated from the unlabelled competition test feature table |
| `data/home_credit_batch_predictions_30.csv` | Example scored output for that sample |

The inference bundle is a trusted `joblib` artifact. Only load model bundles produced by the project's trusted workflow; loading arbitrary pickle/joblib files can execute code.

### 4.4 Secrets and access control

Credentials are supplied to GitHub Actions as repository secrets and passed to scripts through environment variables. The workflows use:

- `KAGGLE_API_TOKEN` for the Kaggle download.
- `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` for R2 authentication (mapped to the AWS-compatible environment variable names in workflows).
- `R2_ENDPOINT_URL` for the account-specific R2 S3 endpoint.

The bucket is private. Credentials, raw customer-level competition data, and secret files must not be committed to GitHub. The Streamlit application does not need R2 credentials because its verified bundle and compact analytics snapshots are published into the repository before deployment.

---

## 5. Data quality, processing, and feature engineering

### 5.1 Source integrity and audit

Before transformations, the pipeline retrieves the source manifest and re-checks each source object against its recorded size and SHA-256 checksum. The data-quality workflow then profiles the source tables using DuckDB and Polars.

Audits include:

- Row and column counts for each source table.
- Null counts and missingness percentages.
- Configured primary-key null, uniqueness, and duplicate-row checks.
- Target distribution in the labelled application training table.
- Candidate sentinel values such as numeric `-1` and `365243`, and categorical `XNA` / `XAP`.
- Cross-table relationship and orphan-key diagnostics.
- Source object size and SHA-256 verification.

A candidate sentinel is reported for semantic review; the pipeline does not automatically replace every candidate sentinel. Raw source objects remain unchanged.

### 5.2 CSV to Parquet processing

`scripts/statistical_investigation.py` reads the original CSV files from R2, verifies each one, and uses DuckDB to infer and profile schemas. It writes the eight modelling tables as Parquet with Zstandard compression under `processed/`.

The processing stage also records quantiles for numeric columns, null counts, sentinel candidates, key checks, target distribution, and relationship diagnostics. The columns dictionary and submission template stay in `raw/` but are excluded from the modelling Parquet set.

### 5.3 Applicant-level relationship mapping

`scripts/feature_engineering.py` reads the processed Parquet tables and first verifies their size and SHA-256 values against `processed/latest/reports/processed_manifest.json`.

The six one-to-many historical sources are mapped to applicants as follows:

| Historical source | Applicant mapping |
|---|---|
| `bureau` | Already contains `SK_ID_CURR` |
| `previous_application` | Already contains `SK_ID_CURR` |
| `credit_card_balance` | Resolve `SK_ID_PREV` through `previous_application` |
| `installments_payments` | Resolve `SK_ID_PREV` through `previous_application` |
| `POS_CASH_balance` | Resolve `SK_ID_PREV` through `previous_application` |
| `bureau_balance` | Resolve `SK_ID_BUREAU` through `bureau` |

Child records without verified parent keys are excluded from applicant attribution in the derived view. Their source rows remain in immutable raw data, and orphan counts are recorded in the feature manifest.

Each history family is aggregated to one row per `SK_ID_CURR`. For eligible numeric columns, the aggregate builder calculates row count and summary statistics (mean, minimum, maximum, sum, and sample standard deviation). The resulting customer-level aggregates are left-joined to the application training and test tables.

The final train/test schemas are checked for alignment and duplicate applicant keys. `TARGET` is retained only in the training feature table. The feature manifest records the source checksums, train/test object keys, application feature columns, historical aggregate columns, excluded relationship identifiers, and timing limitations.

### 5.4 Identifier-leakage correction

An earlier feature-aggregation issue showed why join keys must never be treated as measurements. When duplicate `SK_ID_CURR` fields were selected from joined tables, DuckDB could rename the duplicate column to a name such as `SK_ID_CURR_1`. A numeric aggregation could then mistakenly treat that identifier as a model feature.

The corrected feature builder:

- Excludes `SK_ID_CURR`, `SK_ID_BUREAU`, `SK_ID_PREV`, and other configured relationship identifiers from numeric aggregation.
- Strips trailing numeric collision suffixes when checking identifier names, so fields such as `SK_ID_CURR_1` are also blocked.
- Rejects identifier-derived aggregate names before they enter the final feature manifest.
- Re-audits the materialized train and test Parquet schemas after joins.
- Keeps legitimate variables such as `DAYS_ID_PUBLISH`; it does not remove every field containing the text `ID`.

`SK_ID_CURR` remains as row-identification and join metadata in the feature tables, but it is not a model feature.

### 5.5 Application-only feature contract for Phase 6

The active model begins with **120 application-table features** and adds five engineered fields:

| Derived field | Definition |
|---|---|
| `CREDIT_TO_INCOME` | `AMT_CREDIT / AMT_INCOME_TOTAL` |
| `ANNUITY_TO_INCOME` | `AMT_ANNUITY / AMT_INCOME_TOTAL` |
| `CREDIT_TO_ANNUITY` | `AMT_CREDIT / AMT_ANNUITY` |
| `GOODS_TO_CREDIT` | `AMT_GOODS_PRICE / AMT_CREDIT` |
| `DAYS_EMPLOYED_ANOMALY` | Indicator for the `DAYS_EMPLOYED = 365243` sentinel |

This produces the active **125-feature** model schema. Division by zero and infinite ratio values are converted to missing values for the fitted preprocessing pipeline.

The employment sentinel policy is applied consistently at training and inference:

1. Identify `DAYS_EMPLOYED = 365243`.
2. Set the model-view `DAYS_EMPLOYED` value to missing for those rows.
3. Preserve the information in `DAYS_EMPLOYED_ANOMALY`.
4. Leave the original raw CSV and Parquet source objects unchanged.

Historical aggregates remain stored and available for exploratory analysis, but the Phase 6 bundle explicitly sets `feature_scope=application_only` and `uses_historical_aggregates=false`. This is a deliberate feature-scope restriction, not evidence that historical aggregates have passed a point-in-time audit.

---

## 6. Exploratory data analysis and dashboard evidence

The analytics workbench includes three research views:

### SQL EDA Dashboard

The SQL EDA workflow reads the engineered training and test Parquet tables with DuckDB and publishes compact summaries. The dashboard presents:

- Training/test row counts and numeric feature counts.
- Training target distribution and payment-difficulty prevalence.
- Feature missingness summaries.
- Target-conditioned numeric mean differences and standardized mean differences.
- Categorical risk profiles and level-level default rates.

Standardized mean differences are descriptive univariate diagnostics. They are not causal effects and are not standalone feature-selection rules.

### Python Data Cleaning & Quality

This view surfaces source-table profiles and the reviewed audit snapshots, including duplicates, missingness, numeric distribution summaries, sentinel candidates, domain checks, foreign-key diagnostics, and source-integrity checks. It presents evidence; it does not silently rewrite raw data.

### Model Metrics & Graphs

This view exposes model comparison and calibration evidence, including selected candidates, repeated-fold metrics, paired experiment summaries, and limitations. It also keeps prior Phase 2F results visible as historical experiment evidence; those historical results should not be confused with the active Phase 6 inference bundle.

The analytics snapshots are published from R2 to `artifacts/analytics/` through GitHub Actions. Streamlit reads these compact repository files instead of downloading the full source dataset.

---

## 7. Model development and selection

### 7.1 Candidate models

Phase 6 is the current active model-selection stage. It compares predeclared application-only candidates using the same development validation pool:

- Full-feature LightGBM application model.
- More strongly regularized LightGBM.
- Higher-capacity LightGBM.
- LightGBM with balanced class weights.
- Full-feature CatBoost challenger with native categorical handling.
- Diagnostic-only feature-family ablations and feature-quality sensitivity variants.

Feature-family diagnostics include removing external source scores, removing the four derived ratios, and removing sensitive-adjacent/proxy fields. These are diagnostic experiments only; they cannot automatically change the production feature policy. Missingness filters are fitted inside each training fold rather than using the validation fold.

### 7.2 Validation protocol

The Phase 6 protocol is:

1. Reconstruct the Phase 1 development pool and exclude the previously evaluated Phase 1 random holdout from candidate comparison.
2. Use **three repeats of three-fold stratified out-of-fold validation** for each eligible candidate.
3. Fit imputation, encoding, and feature-quality transformations within each training fold.
4. Generate out-of-fold probabilities for the development rows.
5. Apply a **five-fold cross-fitted sigmoid calibration** to the out-of-fold predictions for calibrated metric reporting.
6. Compare the predeclared eligible candidates using mean raw PR-AUC; report other ranking and calibration metrics as supporting evidence.
7. Refit the selected model using labelled training rows and package its model, calibrator, schema, and metadata.

The workflow does not run an automated hyperparameter search and does not optimize a lending threshold. The selected candidate is the development-best model among the predeclared promotion-eligible candidates, not a claim of externally validated performance.

### 7.3 Candidate comparison

Mean raw PR-AUC from the published Phase 6 report:

| Candidate | Model | Mean raw PR-AUC | Selection status |
|---|---|---:|---|
| `lgbm_application_all` | LightGBM | **0.251374** | Selected |
| `lgbm_application_regularized` | LightGBM | 0.251283 | Eligible challenger |
| `lgbm_application_balanced` | LightGBM | 0.250531 | Eligible challenger |
| `lgbm_application_higher_capacity` | LightGBM | 0.248737 | Eligible challenger |
| `catboost_application_all` | CatBoost | 0.248638 | Eligible challenger |
| Without derived ratios | LightGBM | 0.242553 | Diagnostic only |
| Without sensitive-adjacent fields | LightGBM | 0.241020 | Diagnostic only |
| Without external source scores | LightGBM | 0.192971 | Diagnostic only |

The full-feature LightGBM candidate had the highest mean raw PR-AUC among the predeclared eligible candidates. The difference to the more strongly regularized candidate is small; the report is retained so that this choice is transparent and reproducible.

### 7.4 Active model metrics

The published report records these mean cross-fitted sigmoid-calibrated development metrics for `lgbm_application_all`:

| Metric | Mean value |
|---|---:|
| PR-AUC | 0.251353 |
| ROC-AUC | 0.766457 |
| Brier score | 0.067368 |
| Log loss | 0.243730 |

These are **development out-of-fold metrics**, not temporal test results or independent external validation. They describe performance under the project's stratified development protocol and should be interpreted within that limitation.

### 7.5 Model bundle contents

`artifacts/home_credit_inference_bundle.joblib` contains the fitted probability-capable estimator, sigmoid calibrator, candidate identifier, model type, ordered feature-column list, feature count, ratio feature declarations, categorical-field metadata, training-source checksum, model version, and validation/status metadata.

Important active bundle properties:

| Property | Value |
|---|---|
| Candidate | `lgbm_application_all` |
| Model type | `lightgbm` |
| Feature count | `125` |
| Feature scope | `application_only` |
| Historical aggregates used | `false` |
| Calibration method | `sigmoid` |
| Positive class | `1` |
| Threshold | `null` |
| Bundle status | `portfolio_demo_not_approved_for_lending` |

The sigmoid calibrator is estimated from the mean repeated out-of-fold development predictions and transferred to the final full-labelled-data refit. The report explicitly records that this transfer is approximate.

### 7.6 Feature-importance evidence

The post-publish audit aggregates LightGBM gain and split importance from transformed pipeline features back to the original input fields. The highest gain-share fields in the current audit include `EXT_SOURCE_3`, `EXT_SOURCE_2`, `CREDIT_TO_ANNUITY`, `EXT_SOURCE_1`, and `GOODS_TO_CREDIT`.

Feature importance reflects how the fitted model used input fields. It is not a causal explanation, fairness certification, proof of data quality, or justification for lending policy.

---

## 8. Inference bundle publishing and release checks

After a Phase 6 benchmark, the release workflow:

1. Validates that the bundle schema is unique and contains the expected 125 input fields.
2. Rejects identifier-derived model features and historical aggregate features.
3. Verifies the employment-sentinel treatment and feature-quality evidence.
4. Confirms that the selected candidate is in the predeclared eligible candidate set.
5. Confirms that the report's bundle checksum matches the generated model bundle.
6. Uploads the bundle and report to the run-specific and `latest/` R2 prefixes.
7. Downloads the latest R2 bundle into `artifacts/` and validates it before committing it to `main`.

The separate post-publish inference audit downloads the published bundle again, validates its checksum, executes the real preprocessing, `predict_proba`, and sigmoid calibration path on deterministic synthetic schema-complete cases, and records the resulting checks plus feature importance in `artifacts/phase6_inference_audit.json`.

The latest recorded post-publish audit status is `passed`. Its smoke test uses synthetic fixtures to verify that the inference path runs; it is **not** a real-applicant test, external validation, or evidence that probability estimates are accurate for a new population.

---

## 9. Streamlit application

**Open the deployed application:** [https://home-credit-risk-intelligence.streamlit.app/](https://home-credit-risk-intelligence.streamlit.app/)

The app is implemented in `dashboard/app.py` and is deployed on Streamlit Community Cloud. It is a Streamlit-only application; there is no FastAPI inference server or Render service in the current scoring path.

### 9.1 Analytics area

- **SQL EDA Dashboard:** target distribution, missingness, numerical associations, and categorical profiles.
- **Python Data Cleaning & Quality:** source integrity, row/column profiles, duplicate checks, sentinel candidates, domain checks, and relationship diagnostics.
- **Model Metrics & Graphs:** model experiment comparisons, calibration evidence, and model-selection limitations.

### 9.2 Single customer scoring

The Single customer tab accepts one JSON object and provides a downloadable JSON template with the exact active feature names. The app prepares the input, calculates missing engineered ratios when source columns are present, applies the employment-sentinel policy, aligns the 125 model features, and displays the estimated probability of payment difficulties.

For this single-record workflow, omitted model fields can be supplied as null, but the interface warns about missing feature coverage. Large missing-value shares should make the estimate less informative; the app flags those cases.

### 9.3 Batch scoring

The Batch scoring tab accepts a feature-engineered CSV with:

- One applicant per row.
- `SK_ID_CURR` as a customer identifier.
- Exactly the 125 model feature columns in the active bundle's schema.
- No `TARGET` label.
- No duplicate or missing applicant IDs.
- No unexpected or missing model feature columns.

The batch workflow currently limits uploads to **5,000 rows** for the free-tier application. The app validates the input before scoring and refuses empty/header-only CSV files. A CSV with headers but no applicant records cannot produce any predictions.

The app displays the probability estimate, an illustrative absolute probability band, and an upload-relative ranking group. It also allows the user to inspect applicant-level feature rows and download a complete scored CSV. The export checks that every uploaded applicant is represented exactly once and sorts the rows from highest to lowest predicted probability.

**Batch output fields:**

| Output field | Meaning |
|---|---|
| `Customer ID` | `SK_ID_CURR` from the upload |
| `Predicted probability` | Calibrated estimated probability for `TARGET = 1` |
| `Absolute probability band` | Display-only band: Low below 20%, Medium from 20% to below 50%, High at or above 50% |
| `Relative probability group` | Lower, middle, or upper third within the uploaded batch only |

These bands are illustrative UI groupings. They are not validated operating cutoffs or lending thresholds. The relative group is specific to the rows in the current upload. No predicted 0/1 class label is exposed.

The model does **not** produce applicant-level confidence intervals or a statistical confidence score. A high predicted probability is not the same as model confidence.

### 9.4 Input templates and example files

The Batch scoring page provides a blank CSV template containing the ID field and the 125 active feature headers. A blank template is intentionally header-only; it must be populated with applicant rows before scoring.

The app also provides a populated 30-row example file when its header exactly matches the active model schema. That sample is generated from the unlabelled competition test feature table, contains no `TARGET` label, and is intended only to demonstrate the upload and export workflow.

The repository's small sample files are:

- `data/home_credit_batch_scoring_30.csv` — 30-row example input.
- `data/home_credit_batch_predictions_30.csv` — example predicted-probability output.

---

## 10. Repository structure

```text
home-credit-risk-intelligence/
├── .github/
│   └── workflows/                 # Ingestion, audits, feature engineering, model and publish workflows
├── artifacts/
│   ├── analytics/                  # Compact dashboard snapshots
│   ├── home_credit_inference_bundle.joblib
│   ├── phase6_clean_application_benchmark_report.json
│   └── phase6_inference_audit.json
├── dashboard/
│   ├── app.py                      # Streamlit entry point
│   ├── analytics.py                # Loads and summarizes analytics snapshots
│   ├── inference.py                # Feature preparation and calibrated inference
│   ├── batch_scoring.py             # Batch probability summaries and complete CSV export
│   ├── bundle_utils.py              # Bundle download and integrity checks
│   └── requirements.txt
├── data/
│   ├── home_credit_batch_scoring_30.csv
│   └── home_credit_batch_predictions_30.csv
├── docs/                           # Cleaning, validation, modelling and deployment decisions
├── scripts/
│   ├── ingest_home_credit.py
│   ├── audit_home_credit.py
│   ├── statistical_investigation.py
│   ├── feature_engineering.py
│   ├── sql_eda.py
│   ├── phase6_clean_application_benchmark.py
│   ├── publish_streamlit_bundle.py
│   └── audit_published_inference_bundle.py
├── tests/                          # Unit, regression, schema and inference tests
├── requirements.txt
├── requirements-phase6.txt
└── README.md
```

The full workflow definitions live under `.github/workflows/`. Supporting scripts for earlier Phase 1–5 research and the earlier Phase 2F experiments remain in the repository as provenance and diagnostics. The active deployed model is the Phase 6 application-only bundle.

---

## 11. Reproduce the project

### 11.1 Run the dashboard locally

The deployed app reads the reviewed model bundle and analytics snapshots from the repository. No R2 credentials are needed just to run the dashboard locally.

```bash
git clone https://github.com/Harshithpatali/home-credit-risk-intelligence.git
cd home-credit-risk-intelligence

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

### 11.2 Configure data-pipeline secrets

To run ingestion or R2-backed workflows, configure the following GitHub Actions repository secrets:

```text
KAGGLE_API_TOKEN
R2_ACCESS_KEY_ID
R2_SECRET_ACCESS_KEY
R2_ENDPOINT_URL
```

The workflows map the R2 access credentials to the AWS-compatible variable names consumed by `boto3`. Keep the bucket private and do not place these values in source code, Streamlit secrets, README files, notebooks, or committed `.env` files.

### 11.3 Main GitHub Actions workflows

| Workflow | Purpose |
|---|---|
| `ingest-home-credit.yml` | Download the Kaggle archive and upload validated raw CSVs to R2 |
| `audit-home-credit.yml` | Verify raw R2 objects and profile the original source tables |
| `full-pipeline.yml` | Manually approved end-to-end pipeline for audit, processing, features, EDA, and earlier LightGBM experiments |
| `feature-engineering.yml` | Verify processed R2 Parquet and rebuild customer-level feature tables |
| `sql-eda.yml` | Build SQL EDA and risk-profile snapshots |
| `phase6-clean-application-benchmark.yml` | Run the current application-only LightGBM/CatBoost benchmark and publish its bundle/report |
| `publish-streamlit-bundle.yml` | Fetch and validate the latest Phase 6 R2 bundle, then publish it into `artifacts/` |
| `phase6-inference-audit.yml` | Execute the published inference path and write feature-importance audit evidence |
| `publish-analytics-snapshots.yml` | Copy compact approved analytics outputs into `artifacts/analytics/` |
| `ci.yml` | Compile Python modules and run the repository test suite |
| `create-30-row-batch-sample.yml` | Generate and validate the 30-row batch input and example predictions |

The full end-to-end workflow is manually gated because it can write mutable `latest/` objects in R2. Its current sequence is documented in `docs/PIPELINE_ORCHESTRATION.md`. Check the actual conclusion and artifacts for each GitHub Actions run; a skipped or in-progress run is not a successful execution.

---

## 12. Validation, limitations, and responsible use

The current release is a successful, auditable **portfolio inference-bundle publication**, not an approval for lending use. Several validation gates remain open:

1. **No verified decision timestamp for the application table.** The current 2018 source does not provide a verified application decision timestamp for each row, so valid temporal evaluation of this scorer is blocked.
2. **Historical aggregates are not point-in-time proven.** The history aggregation process does not establish that each underlying record existed before the relevant application decision. Those aggregates are excluded from the active scorer.
3. **Application-field availability is not independently audited.** Application-only modelling removes the historical-table timing dependency but does not prove every application field was available at the original decision time.
4. **No compatible independent mature labelled cohort is available.** A differently labelled credit-risk dataset cannot be called direct external validation of this model merely because its target also describes default or delinquency.
5. **The previous random holdout is not a fresh final test.** It was previously evaluated and is excluded from the Phase 6 development candidate comparison.
6. **The Kaggle test split is unlabelled.** Its predictions cannot be used to calculate predictive-performance metrics.
7. **Fairness has not been certified.** Sensitive-adjacent/proxy feature ablations are descriptive diagnostics, not subgroup fairness, calibration, or legal-compliance audits.
8. **Calibration transfer is approximate.** The sigmoid calibrator is fit from out-of-fold development predictions and transferred to the final refit; this is documented in the bundle metadata and benchmark report.

The next meaningful validation milestone is an independently sourced, fully matured cohort with a documented compatible target and point-in-time feature provenance, followed by temporal/external performance evaluation and a dedicated fairness audit. Further tuning on the same development pool does not resolve these blockers.

### Responsible-use statement

- Do not use this project to approve, decline, price, rank, or otherwise make decisions about real credit applicants.
- Do not treat the display bands as decision thresholds.
- Do not interpret feature importance as causality or fairness evidence.
- Do not claim temporal validation, independent external validation, or fairness certification.
- Use the app and sample files for portfolio demonstration, software testing, and educational analysis only.

---

## 13. Technology stack

| Area | Tools |
|---|---|
| Data source | Kaggle Home Credit Default Risk |
| Cloud object storage | Cloudflare R2 (S3-compatible API) |
| Data transfer | `boto3`, Kaggle CLI |
| Data processing | DuckDB, Polars, Pandas, PyArrow |
| Modelling | LightGBM, scikit-learn, CatBoost challenger |
| Calibration and metrics | Logistic regression sigmoid calibration, scikit-learn metrics |
| Application | Streamlit |
| Automation and CI | GitHub Actions, pytest |
| Artifact format | Parquet (Zstandard compression), JSON, CSV, Joblib |

---

## 14. Project links

- **Live Streamlit application:** [home-credit-risk-intelligence.streamlit.app](https://home-credit-risk-intelligence.streamlit.app/)
- **GitHub repository:** [github.com/Harshithpatali/home-credit-risk-intelligence](https://github.com/Harshithpatali/home-credit-risk-intelligence)
- **Dataset source:** [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)

---

*Maintained as a data-science portfolio project. Model status, dataset lineage, evaluation limitations, and release metadata should be reviewed before interpreting any displayed score.*

## 15. Phase 7 feature governance and storage retention

The active 125-feature application-only scorer now has an explicit availability register at [docs/FEATURE_AVAILABILITY_REGISTER.csv](docs/FEATURE_AVAILABILITY_REGISTER.csv). All fields are marked `NOT_VERIFIED` until source-level evidence establishes that each value was available before the original credit decision. This is intentional: the public Home Credit application table does not provide a verified per-row decision timestamp. The governance gates and evidence requirements are documented in [docs/PHASE7_FEATURE_GOVERNANCE.md](docs/PHASE7_FEATURE_GOVERNANCE.md).

The R2 bucket has been reduced to source data, current processed/feature outputs, latest audit snapshots and the active Phase 6 release. Historical run directories and superseded Phase 2–5 model/prediction artifacts were removed. To prevent accumulation, [scripts/prune_r2_artifacts.py](scripts/prune_r2_artifacts.py) provides an allow-list-based retention utility. It defaults to dry-run; deletion requires an explicit `--apply` flag. Its policy is covered by [tests/test_r2_retention.py](tests/test_r2_retention.py). The same policy is available through the manually triggered `Home Credit R2 Storage Maintenance` GitHub Actions workflow; its `apply` input defaults to false.

**Remaining release blockers:** independent mature-cohort validation, verified temporal feature provenance, and subgroup/intersectional fairness evaluation. These cannot be solved by additional tuning on the current random development split, and the project remains a portfolio demonstration rather than a lending decision system.


---

## 12. Analyst reliability workbench (Phases 7–11)

The dashboard now includes an **Analyst reliability** workbench alongside scoring and model evidence.

- **Feature provenance:** `docs/feature_availability_audit.csv` lists all 125 active model features, their source family, evidence required and proxy-risk review flag. All 125 remain `NOT_VERIFIED`; application-table membership is not point-in-time proof. The dashboard requires an explicit research-only acknowledgement before scoring while this gate remains open.
- **Calibration:** reliability diagram / equal-frequency decile table, calibration intercept and slope, expected calibration error (ECE), Brier skill against the cohort-prevalence baseline, and optional fold-wise stability.
- **Fairness investigation:** subgroup ROC-AUC, PR-AUC, calibration intercept/slope/ECE, Brier score, false-positive/false-negative rates, positive-prediction rates at an explicitly analysis-only threshold, Wilson intervals for rates and bootstrap intervals for AUC/PR-AUC/Brier. Small groups are suppressed. Intersectional groups must be evaluated explicitly.
- **Local explanations:** optional TreeSHAP for a single applicant when the bundled model and preprocessing pipeline are supported. SHAP values are associations with the model output, not causal effects or approved adverse-action reasons.
- **Drift and OOD screening:** numeric and categorical PSI plus a numeric reference-fitted Isolation Forest. Both require a representative, versioned reference population; the dashboard does not treat synthetic data or the scored batch itself as a valid reference.
- **Scoring traceability:** batch exports include model version and UTC scoring timestamp. A session-scoped comparison of recent batch aggregates is shown without applicant IDs or feature rows; it resets when the Streamlit session ends. Durable history requires a governed database, retention controls and access policy.

### What is not yet validated

No compatible, independently matured external cohort has been accepted for direct external validation. Datasets with different target definitions, populations, outcome windows or feature lineage may support transferability research, but must not be reported as direct external validation. See [Phase 8 external validation gate](docs/PHASE8_EXTERNAL_VALIDATION_GATE.md).

The new diagnostics do not retroactively create evidence. They become valid empirical findings only when run on suitable labelled evaluation data and representative reference populations. The current Phase 6 development metrics remain development estimates, not external performance. This remains a portfolio research demonstration, not a lending decision system.


**Evaluator scope warning:** the existing Phase 4 frozen-cohort evaluator uses the historical full-feature pipeline and is not the active Phase 6 application-only 125-feature scorer. A Phase 4 evaluation result must not be presented as external validation of the current Streamlit model.


---

## Model governance status (December 2026)

- **Phase 4:** nested development validation completed; nine-member LightGBM scorer, calibration and diagnostic threshold frozen. See [the Phase 4 baseline record](docs/PHASE4_FROZEN_BASELINE.md).
- **Phase 7:** all 125 active Phase 6 features remain `NOT_VERIFIED` for point-in-time availability. Run `python scripts/validate_feature_availability_audit.py` to check the evidence register; current release status remains blocked.
- **Phase 8:** no compatible independently matured external cohort has been approved. Follow [the cohort intake checklist](docs/PHASE8_COHORT_INTAKE.md) before evaluation.
- **Release gate:** Phase 4 historical and Phase 6 application-only feature contracts are different. Phase 4 results must not be presented as validation of Phase 6. See [the model release gate](docs/MODEL_RELEASE_GATE.md).

The Phase 4 workflow no longer runs automatically after Phase 3. Refreezing requires an explicit manual approval input and an independent script-side check. This is a research portfolio project, not an approved credit decision system.
