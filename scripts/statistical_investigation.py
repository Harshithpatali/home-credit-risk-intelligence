"""Build statistically audited Parquet datasets from Home Credit raw R2 objects.

Raw CSVs remain immutable under raw/. Curated modelling tables and investigation
reports are written under processed/ in the private R2 bucket.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import duckdb
import polars as pl

BUCKET = os.environ.get("R2_BUCKET", "home-credit-risk-data")
MANIFEST_KEY = "metadata/ingestion_manifest.json"
# Reference documentation and Kaggle submission template are not modelling tables.
MODELLING_FILES = [
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
    "POS_CASH_balance.csv",
    "previous_application.csv",
]
EXPECTED_FILES = set(MODELLING_FILES + [
    "HomeCredit_columns_description.csv", "sample_submission.csv"
])
KEYS = {
    "application_train.csv": "SK_ID_CURR",
    "application_test.csv": "SK_ID_CURR",
    "bureau.csv": "SK_ID_BUREAU",
    "previous_application.csv": "SK_ID_PREV",
}
RELATIONSHIPS = [
    ("bureau.csv", "SK_ID_CURR", "application_train.csv", "SK_ID_CURR", "bureau_to_train"),
    ("bureau.csv", "SK_ID_CURR", "application_test.csv", "SK_ID_CURR", "bureau_to_test"),
    ("bureau_balance.csv", "SK_ID_BUREAU", "bureau.csv", "SK_ID_BUREAU", "bureau_balance_to_bureau"),
    ("previous_application.csv", "SK_ID_CURR", "application_train.csv", "SK_ID_CURR", "previous_to_train"),
    ("previous_application.csv", "SK_ID_CURR", "application_test.csv", "SK_ID_CURR", "previous_to_test"),
    ("credit_card_balance.csv", "SK_ID_PREV", "previous_application.csv", "SK_ID_PREV", "card_to_previous"),
    ("installments_payments.csv", "SK_ID_PREV", "previous_application.csv", "SK_ID_PREV", "installments_to_previous"),
    ("POS_CASH_balance.csv", "SK_ID_PREV", "previous_application.csv", "SK_ID_PREV", "pos_to_previous"),
]
SENTINEL_VALUES = [-1, 365243]


def required_env() -> str:
    names = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")
    endpoint = os.environ["R2_ENDPOINT_URL"].strip()
    if not endpoint.startswith("https://"):
        raise ValueError("R2_ENDPOINT_URL must be an HTTPS Cloudflare R2 S3 endpoint.")
    return endpoint


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def qident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def qliteral(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def main() -> None:
    endpoint = required_env()
    s3 = boto3.client("s3", endpoint_url=endpoint, region_name="auto")
    manifest_obj = s3.get_object(Bucket=BUCKET, Key=MANIFEST_KEY)
    manifest = json.loads(manifest_obj["Body"].read())
    manifest_files = {
        item["key"].split("/", 1)[-1]: item for item in manifest.get("files", [])
    }
    missing = EXPECTED_FILES - manifest_files.keys()
    if missing:
        raise RuntimeError("Manifest is missing expected files: " + ", ".join(sorted(missing)))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    created_at = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="home-credit-investigation-") as temp:
        root = Path(temp)
        con = duckdb.connect(database=":memory:")
        con.execute("SET threads TO 2")
        con.execute("SET memory_limit='5GB'")
        con.execute("SET preserve_insertion_order=false")
        table_summaries: list[dict[str, Any]] = []
        column_profiles: list[dict[str, Any]] = []
        sentinel_profiles: list[dict[str, Any]] = []
        integrity: list[dict[str, Any]] = []
        processed_manifest: list[dict[str, Any]] = []

        try:
            # Download and verify all source objects before any transformation.
            for filename in sorted(EXPECTED_FILES):
                item = manifest_files[filename]
                destination = root / filename
                s3.download_file(BUCKET, item["key"], str(destination))
                actual_size = destination.stat().st_size
                actual_hash = sha256_file(destination)
                size_ok = actual_size == int(item["size_bytes"])
                hash_ok = actual_hash == item["sha256"]
                integrity.append({
                    "file": filename,
                    "size_match": size_ok,
                    "sha256_match": hash_ok,
                    "actual_size_bytes": actual_size,
                    "actual_sha256": actual_hash,
                })
                if not (size_ok and hash_ok):
                    raise RuntimeError(f"Source integrity verification failed: {filename}")

            # Register CSVs as DuckDB views; write Parquet without altering raw objects.
            for filename in MODELLING_FILES:
                source = root / filename
                view = Path(filename).stem
                con.execute(
                    f"CREATE OR REPLACE VIEW {qident(view)} AS "
                    f"SELECT * FROM read_csv_auto({qliteral(str(source))}, "
                    "sample_size=50000, ignore_errors=false)"
                )
                schema = con.execute(
                    f"DESCRIBE SELECT * FROM {qident(view)}"
                ).fetchall()
                row_count = int(con.execute(
                    f"SELECT COUNT(*) FROM {qident(view)}"
                ).fetchone()[0])
                if not schema or row_count == 0:
                    raise RuntimeError(f"Empty or schema-less source table: {filename}")

                # Compute null and sentinel counts in one aggregate scan per table.
                aggregate_exprs = []
                aggregate_labels = []
                for i, (column, dtype, *_) in enumerate(schema):
                    aggregate_exprs.append(
                        f"COUNT(*) FILTER (WHERE {qident(column)} IS NULL) AS {qident('null_' + str(i))}"
                    )
                    aggregate_labels.append(("null", column, dtype, None))
                    upper_dtype = dtype.upper()
                    if upper_dtype.startswith(("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "FLOAT", "DOUBLE", "DECIMAL")):
                        for sentinel in SENTINEL_VALUES:
                            aggregate_exprs.append(
                                f"COUNT(*) FILTER (WHERE {qident(column)} = {sentinel}) AS {qident('sentinel_' + str(i) + '_' + str(sentinel))}"
                            )
                            aggregate_labels.append(("sentinel", column, dtype, sentinel))
                    elif upper_dtype in ("VARCHAR", "STRING"):
                        for sentinel in ("XNA", "XAP"):
                            aggregate_exprs.append(
                                f"COUNT(*) FILTER (WHERE UPPER(TRIM(CAST({qident(column)} AS VARCHAR))) = {qliteral(sentinel)}) AS {qident('sentinel_' + str(i) + '_' + sentinel)}"
                            )
                            aggregate_labels.append(("sentinel", column, dtype, sentinel))
                aggregate_values = con.execute(
                    f"SELECT {', '.join(aggregate_exprs)} FROM {qident(view)}"
                ).fetchone()
                for position, label in enumerate(aggregate_labels):
                    kind, column, dtype, sentinel = label
                    count = int(aggregate_values[position] or 0)
                    if kind == "null":
                        column_profiles.append({
                            "table": filename, "column": column, "inferred_dtype": dtype,
                            "null_count": count,
                            "null_pct": round(100 * count / row_count, 6),
                        })
                    elif count:
                        sentinel_profiles.append({
                            "table": filename, "column": column,
                            "sentinel_value": sentinel, "count": count,
                            "pct_of_rows": round(100 * count / row_count, 6),
                            "interpretation": "Candidate sentinel; retain pending semantic review.",
                        })

                key_audit = None
                key = KEYS.get(filename)
                if key:
                    cols = [row[0] for row in schema]
                    if key not in cols:
                        raise RuntimeError(f"Expected key {key} missing from {filename}")
                    null_key, distinct_key = con.execute(
                        f"SELECT COUNT(*) FILTER (WHERE {qident(key)} IS NULL), "
                        f"COUNT(DISTINCT {qident(key)}) FROM {qident(view)}"
                    ).fetchone()
                    key_audit = {
                        "column": key, "null_count": int(null_key),
                        "distinct_count": int(distinct_key),
                        "duplicate_rows_excluding_null": max(row_count - int(null_key) - int(distinct_key), 0),
                    }

                target = None
                if filename == "application_train.csv":
                    target_rows = con.execute(
                        "SELECT CAST(TARGET AS VARCHAR), COUNT(*) "
                        "FROM application_train GROUP BY TARGET ORDER BY TARGET"
                    ).fetchall()
                    target = {str(label): int(count) for label, count in target_rows}

                numeric_cols = [
                    row[0] for row in schema
                    if row[1].upper().startswith(("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "FLOAT", "DOUBLE", "DECIMAL"))
                ]
                numeric_summary = {}
                if numeric_cols:
                    agg = []
                    for i, column in enumerate(numeric_cols):
                        c = qident(column)
                        agg.extend([
                            f"MIN({c}) AS {qident('min' + str(i))}",
                            f"quantile_cont({c}, 0.25) AS {qident('q1_' + str(i))}",
                            f"quantile_cont({c}, 0.5) AS {qident('median' + str(i))}",
                            f"quantile_cont({c}, 0.75) AS {qident('q3_' + str(i))}",
                            f"MAX({c}) AS {qident('max' + str(i))}",
                        ])
                    values = con.execute(
                        f"SELECT {', '.join(agg)} FROM {qident(view)}"
                    ).fetchone()
                    for i, column in enumerate(numeric_cols):
                        numeric_summary[column] = {
                            "min": values[i * 5], "q25": values[i * 5 + 1],
                            "median": values[i * 5 + 2], "q75": values[i * 5 + 3],
                            "max": values[i * 5 + 4],
                        }

                table_summaries.append({
                    "table": filename, "rows": row_count, "columns": len(schema),
                    "key_audit": key_audit, "target_distribution": target,
                    "numeric_quantiles": numeric_summary,
                })

                parquet_path = root / f"{view}.parquet"
                con.execute(
                    f"COPY (SELECT * FROM {qident(view)}) TO {qliteral(str(parquet_path))} "
                    "(FORMAT PARQUET, COMPRESSION ZSTD)"
                )
                parquet_size = parquet_path.stat().st_size
                parquet_hash = sha256_file(parquet_path)
                object_key = f"processed/{view}.parquet"
                s3.upload_file(
                    str(parquet_path), BUCKET, object_key,
                    ExtraArgs={"ContentType": "application/vnd.apache.parquet"},
                )
                processed_manifest.append({
                    "source_file": filename, "object_key": object_key,
                    "rows": row_count, "columns": len(schema),
                    "size_bytes": parquet_size, "sha256": parquet_hash,
                    "compression": "ZSTD",
                    "schema": [{"column": row[0], "dtype": row[1]} for row in schema],
                })
                print(
                    f"PROCESSED {filename}: {row_count:,} rows -> "
                    f"s3://{BUCKET}/{object_key} ({parquet_size:,} bytes)"
                )

            # Cross-table orphan checks. These quantify unmatched foreign keys;
            # they do not assume every source row must have a match.
            relationship_rows = []
            for child_file, child_key, parent_file, parent_key, name in RELATIONSHIPS:
                child_view = Path(child_file).stem
                parent_view = Path(parent_file).stem
                child_count, orphan_count = con.execute(
                    f"SELECT COUNT(*), COUNT(*) FILTER (WHERE p.{qident(parent_key)} IS NULL) "
                    f"FROM {qident(child_view)} c LEFT JOIN "
                    f"(SELECT DISTINCT {qident(parent_key)} FROM {qident(parent_view)} "
                    f"WHERE {qident(parent_key)} IS NOT NULL) p "
                    f"ON c.{qident(child_key)} = p.{qident(parent_key)} "
                    f"WHERE c.{qident(child_key)} IS NOT NULL"
                ).fetchone()
                relationship_rows.append({
                    "relationship": name, "child_table": child_file,
                    "child_key": child_key, "parent_table": parent_file,
                    "parent_key": parent_key, "child_non_null_rows": int(child_count),
                    "orphan_rows": int(orphan_count),
                    "orphan_pct": round(100 * int(orphan_count) / int(child_count), 6) if child_count else 0.0,
                })
        finally:
            con.close()

        # Persist reports and a manifest with checksums for every processed Parquet.
        report = {
            "project": "Home Credit Risk Intelligence",
            "investigation_run_id": run_id, "created_at_utc": created_at,
            "source_manifest": f"s3://{BUCKET}/{MANIFEST_KEY}",
            "source_integrity": {
                "files_checked": len(integrity),
                "all_passed": all(x["size_match"] and x["sha256_match"] for x in integrity),
            },
            "processed_tables": processed_manifest,
            "table_statistics": table_summaries,
            "relationships": relationship_rows,
            "sentinel_candidates": sentinel_profiles,
            "methodology_notes": [
                "Raw CSV objects are immutable; processed Parquet files are separate outputs.",
                "DuckDB read_csv_auto infers source column types; inferred schemas are recorded in the manifest.",
                "Numeric -1 and 365243 and categorical XNA/XAP are reported as candidate sentinels, not automatically replaced.",
                "Relationship orphan counts exclude null child keys and are descriptive, not automatic rejection rules.",
                "Numeric quantiles are computed on the full source table.",
                "The documentation dictionary and sample_submission are retained in raw/ but excluded from modelling Parquet.",
            ],
        }
        outputs = {
            "investigation_report.json": json.dumps(report, indent=2),
            "table_summary.csv": pl.DataFrame([
                {"table": x["table"], "rows": x["rows"], "columns": x["columns"],
                 "key_column": (x["key_audit"] or {}).get("column"),
                 "key_null_count": (x["key_audit"] or {}).get("null_count"),
                 "key_distinct_count": (x["key_audit"] or {}).get("distinct_count"),
                 "duplicate_rows": (x["key_audit"] or {}).get("duplicate_rows_excluding_null"),
                 "target_distribution": json.dumps(x["target_distribution"]) if x["target_distribution"] is not None else None}
                for x in table_summaries
            ]).write_csv(),
            "column_profile.csv": pl.DataFrame(column_profiles).write_csv(),
            "sentinel_candidates.csv": pl.DataFrame(
                sentinel_profiles,
                schema=["table", "column", "sentinel_value", "count", "pct_of_rows", "interpretation"],
                orient="row",
            ).write_csv(),
            "relationship_checks.csv": pl.DataFrame(relationship_rows).write_csv(),
            "source_integrity.csv": pl.DataFrame(integrity).write_csv(),
            "processed_manifest.json": json.dumps({
                "project": "Home Credit Risk Intelligence",
                "run_id": run_id, "created_at_utc": created_at,
                "bucket": BUCKET, "prefix": "processed/",
                "tables": processed_manifest,
            }, indent=2),
        }
        content_types = {
            "investigation_report.json": "application/json",
            "table_summary.csv": "text/csv",
            "column_profile.csv": "text/csv",
            "sentinel_candidates.csv": "text/csv",
            "relationship_checks.csv": "text/csv",
            "source_integrity.csv": "text/csv",
            "processed_manifest.json": "application/json",
        }
        for name, content in outputs.items():
            path = root / name
            path.write_text(content, encoding="utf-8")
            for prefix in (f"processed/runs/{run_id}/reports", "processed/latest/reports"):
                s3.upload_file(
                    str(path), BUCKET, f"{prefix}/{name}",
                    ExtraArgs={"ContentType": content_types[name]},
                )
            print(f"UPLOADED processed report: {name}")

        # Fail closed if any modelling table was omitted from the processed manifest.
        expected_processed = {Path(name).stem for name in MODELLING_FILES}
        actual_processed = {Path(item["source_file"]).stem for item in processed_manifest}
        if actual_processed != expected_processed:
            raise RuntimeError(
                "Processed table inventory mismatch: "
                f"missing={sorted(expected_processed - actual_processed)}, "
                f"unexpected={sorted(actual_processed - expected_processed)}"
            )
        if len(relationship_rows) != len(RELATIONSHIPS):
            raise RuntimeError("Not all configured relationships were evaluated.")

        print(
            f"INVESTIGATION SUCCESS: {len(processed_manifest)} Parquet tables written "
            f"to processed/; {len(relationship_rows)} relationships checked."
        )


if __name__ == "__main__":
    main()
