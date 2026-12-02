# Home Credit Risk Intelligence

A data science project exploring credit default risk using the Home Credit Default Risk competition dataset.

## Raw data ingestion

GitHub Actions downloads the competition archive and uploads the original CSV files to a private Cloudflare R2 bucket. The dataset is never committed to this repository.

### R2 object layout

- raw/application_train.csv
- raw/application_test.csv
- raw/bureau.csv
- raw/bureau_balance.csv
- raw/credit_card_balance.csv
- raw/installments_payments.csv
- raw/POS_CASH_balance.csv
- raw/previous_application.csv
- raw/HomeCredit_columns_description.csv
- raw/sample_submission.csv
- metadata/ingestion_manifest.json

The ingestion script validates the expected CSV inventory, calculates SHA-256 checksums, uploads each file with multipart transfer support, and writes a manifest containing object keys, file sizes and checksums.

### One-time setup

1. Create a private Cloudflare R2 bucket named home-credit-risk-data using Standard storage.
2. Create an R2 API token scoped to this bucket with Object Read & Write permissions.
3. Accept the rules for the Home Credit Default Risk Kaggle competition: https://www.kaggle.com/competitions/home-credit-default-risk
4. Generate Kaggle API credentials.
5. In GitHub, open Settings → Secrets and variables → Actions → New repository secret and add:

| Secret | Value |
|---|---|
| KAGGLE_API_TOKEN | Plain Kaggle API token generated in Kaggle API settings (current CLI token format) |
| R2_ACCESS_KEY_ID | R2 access key ID |
| R2_SECRET_ACCESS_KEY | R2 secret access key |
| R2_ENDPOINT_URL | https://<account-id>.r2.cloudflarestorage.com |

Never commit credentials, Kaggle tokens, raw data or public R2 URLs.

### Run the ingestion workflow

1. Open the repository's Actions tab.
2. Select Ingest Home Credit Dataset.
3. Select Run workflow on the main branch.
4. Open the run and monitor the download, validation and upload logs.
5. In the Cloudflare dashboard, verify the objects under raw/ and metadata/.

The workflow is manual-only. It does not run on every Git push.

### Data engineering and statistical investigation

The **Audit Home Credit Dataset** workflow verifies the ten original R2 objects against the ingestion manifest (size and SHA-256), profiles source-table row/column counts, nulls, selected primary keys and the target distribution, and uploads its reports under `audit/latest/` and `audit/runs/<run-id>/`.

The **Statistical Investigation and Parquet Processing** workflow runs automatically on every push to `main` (and can also be started manually). It:

1. Re-verifies source objects against the immutable ingestion manifest.
2. Profiles null values, candidate sentinel values (`-1`, `365243`, `XNA`, `XAP`), numeric quantiles and target distribution.
3. Checks selected cross-table relationships and reports orphan-key counts.
4. Converts the eight modelling tables into Zstandard-compressed Parquet without modifying the raw CSVs.
5. Uploads processed tables, checksums, schemas and investigation reports to the private R2 bucket.

#### R2 processed layout

- `processed/application_train.parquet`
- `processed/application_test.parquet`
- `processed/bureau.parquet`
- `processed/bureau_balance.parquet`
- `processed/credit_card_balance.parquet`
- `processed/installments_payments.parquet`
- `processed/POS_CASH_balance.parquet`
- `processed/previous_application.parquet`
- `processed/latest/reports/processed_manifest.json`
- `processed/latest/reports/investigation_report.json`
- `processed/latest/reports/table_summary.csv`
- `processed/latest/reports/column_profile.csv`
- `processed/latest/reports/sentinel_candidates.csv`
- `processed/latest/reports/relationship_checks.csv`
- `processed/latest/reports/source_integrity.csv`
- `processed/runs/<run-id>/reports/` (run-specific report copies)

The processed Parquet tables use DuckDB's inferred source schema; exact column types, row counts, object sizes and SHA-256 checksums are recorded in the processed manifest. Candidate sentinel values are reported, not automatically replaced. The documentation dictionary and sample submission remain in `raw/` and are excluded from modelling Parquet.


### R2 verification and customer-level feature engineering

The **R2 Verification and Feature Engineering** workflow runs on every push to `main` and can be started manually. It:

1. Checks that all eight processed Parquet source objects exist in R2 and match the manifest's object sizes and SHA-256 hashes.
2. Maps credit-card, instalment and POS cash history through `SK_ID_PREV` to `SK_ID_CURR`; maps bureau-balance history through `SK_ID_BUREAU`.
3. Aggregates every one-to-many history source to one row per customer before joining it to the application tables.
4. Creates count, mean, minimum, maximum, sum and sample-standard-deviation features for numeric history columns.
5. Verifies customer-key uniqueness, train/test feature-column alignment and that `TARGET` exists only in training.
6. Uploads run-specific and latest engineered Parquet outputs and a feature manifest to R2. Each output is checked with an R2 HEAD request and object-size comparison after upload.

#### R2 feature layout

- `features/runs/<run-id>/features_train.parquet`
- `features/runs/<run-id>/features_test.parquet`
- `features/runs/<run-id>/feature_manifest.json`
- `features/latest/features_train.parquet`
- `features/latest/features_test.parquet`
- `features/latest/feature_manifest.json`

This phase deliberately does not impute missing values, replace sentinel values, encode categorical variables, scale features or select features using the target. Those decisions belong to the subsequent modelling pipeline and must be fitted on training data only.


No raw or processed dataset files are committed to Git. The GitHub-hosted runner uses temporary disk for processing; R2 remains the persistent data store.

### Important

- Kaggle competition rules govern access and use of the dataset. Keep the R2 bucket private and do not redistribute the files.
- GitHub-hosted runners are temporary. The archive and extracted CSVs exist only on the runner during ingestion.
- The runner needs sufficient temporary disk space for the downloaded archive and extracted CSVs.
- Cloudflare R2 usage is subject to the account's current storage and request allowances. Check the R2 dashboard after ingestion.

## Current project status

- [x] Create repository
- [x] Add manual GitHub Actions ingestion workflow
- [x] Add Kaggle-to-R2 ingestion script
- [x] Add raw-data and secret exclusions to .gitignore
- [x] Run first ingestion and verify all 10 R2 objects and the manifest
- [x] Add reproducible R2 integrity checks and DuckDB/Polars profiling workflow
- [x] Validate source integrity and profile cross-table relationships
- [x] Create analytical Parquet datasets
- [x] Add R2 object verification and customer-level feature engineering
- [ ] Review engineered feature distributions and missingness
- [ ] Build leakage-safe model training and validation pipeline


> Engineering note: customer-level feature engineering has passed R2 source-integrity and output checks. SQL-led EDA is configured to run automatically only after a successful feature-engineering workflow; its reports must be reviewed before modelling begins.
