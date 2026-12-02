# Pipeline orchestration

The canonical end-to-end workflow is `.github/workflows/full-pipeline.yml`. It executes source audit and Parquet processing, customer feature engineering, SQL EDA, and model benchmarking sequentially in one job to prevent concurrent writes to mutable `latest/` objects in Cloudflare R2. The individual stage workflows are retained for manual dispatch only.
