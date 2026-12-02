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

### Data engineering and audit

Run the manual **Audit Home Credit Dataset** workflow from the Actions tab after ingestion is complete. It downloads the private R2 objects to the temporary GitHub-hosted runner, verifies every file against the ingestion manifest (size and SHA-256), profiles each CSV with DuckDB, and writes tabular summaries with Polars.

Audit outputs are uploaded to the private bucket:

- audit/latest/audit_report.json
- audit/latest/table_summary.csv
- audit/latest/column_profile.csv
- audit/latest/integrity_check.csv
- audit/runs/<run-id>/ (immutable run-specific copies)

The workflow does not commit raw data or audit output files to Git.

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
- [ ] Validate data-quality findings and cross-table relationships
- [ ] Create analytical Parquet datasets
