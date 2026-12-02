"""Download Home Credit raw objects from R2, verify them, and profile them.

Raw data is downloaded only to the ephemeral GitHub Actions runner. Audit outputs
are written to R2 under audit/ and no source data is committed to Git.
"""
from __future__ import annotations

import csv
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
EXPECTED_FILES = {
    "application_train.csv", "application_test.csv", "bureau.csv",
    "bureau_balance.csv", "credit_card_balance.csv", "installments_payments.csv",
    "POS_CASH_balance.csv", "previous_application.csv",
    "HomeCredit_columns_description.csv", "sample_submission.csv",
}
PRIMARY_KEYS = {
    "application_train.csv": "SK_ID_CURR",
    "application_test.csv": "SK_ID_CURR",
    "bureau.csv": "SK_ID_BUREAU",
    "previous_application.csv": "SK_ID_PREV",
}
TARGET_FILE = "application_train.csv"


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


def profile_file(con: duckdb.DuckDBPyConnection, filename: str, path: Path):
    relation = "source_data"
    # CREATE VIEW cannot use a prepared parameter for this table function.
    # Escape single quotes because the path is embedded as a SQL string literal.
    csv_path = str(path).replace("'", "''")
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {relation} AS "
        f"SELECT * FROM read_csv_auto('{csv_path}', "
        "sample_size=20000, ignore_errors=false)"
    )
    schema = con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
    columns = [{"column": row[0], "dtype": row[1]} for row in schema]
    if not columns:
        raise RuntimeError(f"No columns detected in {filename}")

    expressions = ["COUNT(*) AS row_count"]
    for item in columns:
        expressions.append(
            f"SUM(CASE WHEN {qident(item['column'])} IS NULL THEN 1 ELSE 0 END) "
            f"AS {qident('null__' + item['column'])}"
        )
    aggregate = con.execute(
        f"SELECT {', '.join(expressions)} FROM {relation}"
    ).fetchone()
    row_count = int(aggregate[0])
    null_records: list[dict[str, Any]] = []
    total_nulls = 0
    for index, item in enumerate(columns, start=1):
        null_count = int(aggregate[index] or 0)
        total_nulls += null_count
        null_records.append({
            "file": filename,
            "column": item["column"],
            "dtype": item["dtype"],
            "null_count": null_count,
            "null_pct": round((null_count / row_count) * 100, 6) if row_count else 0.0,
        })

    key = PRIMARY_KEYS.get(filename)
    key_audit = None
    if key:
        if key not in [item["column"] for item in columns]:
            raise RuntimeError(f"Expected key {key} missing from {filename}")
        key_sql = qident(key)
        key_row = con.execute(
            f"SELECT COUNT(*) FILTER (WHERE {key_sql} IS NULL), "
            f"COUNT(DISTINCT {key_sql}) FROM {relation}"
        ).fetchone()
        null_keys, distinct_keys = map(int, key_row)
        key_audit = {
            "column": key,
            "null_count": null_keys,
            "distinct_count": distinct_keys,
            "duplicate_rows": max(row_count - null_keys - distinct_keys, 0),
        }

    target_distribution = None
    if filename == TARGET_FILE:
        target_rows = con.execute(
            f"SELECT CAST(TARGET AS VARCHAR), COUNT(*) FROM {relation} "
            "GROUP BY TARGET ORDER BY TARGET"
        ).fetchall()
        target_distribution = {str(label): int(count) for label, count in target_rows}

    return {
        "file": filename,
        "row_count": row_count,
        "column_count": len(columns),
        "null_cells": total_nulls,
        "key_audit": key_audit,
        "target_distribution": target_distribution,
    }, null_records, columns


def profile_documentation_file(filename: str, path: Path):
    """Profile the legacy reference CSV using its Windows-1252 text encoding."""
    row_count = 0
    max_columns = 0
    null_counts: list[int] = []
    with path.open("r", encoding="cp1252", newline="") as stream:
        for row in csv.reader(stream):
            row_count += 1
            max_columns = max(max_columns, len(row))
            if len(null_counts) < len(row):
                null_counts.extend([0] * (len(row) - len(null_counts)))
            for index, value in enumerate(row):
                if value.strip() == "":
                    null_counts[index] += 1
    columns = [
        {"column": f"field_{index + 1}", "dtype": "VARCHAR"}
        for index in range(max_columns)
    ]
    null_records = [
        {
            "file": filename,
            "column": columns[index]["column"],
            "dtype": "VARCHAR",
            "null_count": count,
            "null_pct": round((count / row_count) * 100, 6) if row_count else 0.0,
        }
        for index, count in enumerate(null_counts)
    ]
    summary = {
        "file": filename,
        "row_count": row_count,
        "column_count": max_columns,
        "null_cells": sum(null_counts),
        "key_audit": None,
        "target_distribution": None,
        "profile_note": "Reference documentation CSV parsed with cp1252; not a modelling table.",
    }
    return summary, null_records, columns


def main() -> None:
    endpoint = required_env()
    s3 = boto3.client("s3", endpoint_url=endpoint, region_name="auto")
    print(f"Reading manifest: s3://{BUCKET}/{MANIFEST_KEY}")
    manifest_obj = s3.get_object(Bucket=BUCKET, Key=MANIFEST_KEY)
    manifest = json.loads(manifest_obj["Body"].read())
    manifest_files = {item["key"].split("/", 1)[-1]: item for item in manifest.get("files", [])}
    missing = EXPECTED_FILES - manifest_files.keys()
    if missing:
        raise RuntimeError("Manifest is missing expected files: " + ", ".join(sorted(missing)))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="home-credit-audit-") as temp:
        root = Path(temp)
        con = duckdb.connect(database=":memory:")
        con.execute("SET threads TO 2")
        con.execute("SET memory_limit='5GB'")
        summaries, all_columns, integrity = [], [], []

        try:
            for filename in sorted(EXPECTED_FILES):
                item = manifest_files[filename]
                key = item["key"]
                destination = root / filename
                print(f"Downloading {key}")
                s3.download_file(BUCKET, key, str(destination))
                actual_size = destination.stat().st_size
                expected_size = int(item["size_bytes"])
                actual_hash = sha256_file(destination)
                expected_hash = item["sha256"]
                size_ok = actual_size == expected_size
                hash_ok = actual_hash == expected_hash
                integrity.append({
                    "file": filename,
                    "object_key": key,
                    "expected_size_bytes": expected_size,
                    "actual_size_bytes": actual_size,
                    "size_match": size_ok,
                    "expected_sha256": expected_hash,
                    "actual_sha256": actual_hash,
                    "sha256_match": hash_ok,
                })
                if not (size_ok and hash_ok):
                    raise RuntimeError(f"Integrity check failed for {filename}")

                # The reference dictionary is legacy Windows-1252 text, not a modelling table.
                if filename == "HomeCredit_columns_description.csv":
                    summary, nulls, schema = profile_documentation_file(filename, destination)
                else:
                    summary, nulls, schema = profile_file(con, filename, destination)
                summaries.append(summary)
                all_columns.extend(nulls)
                print(
                    f"PROFILED {filename}: {summary['row_count']:,} rows, "
                    f"{summary['column_count']} columns"
                )
        finally:
            con.close()

        summary_csv_rows = []
        for item in summaries:
            key_audit = item["key_audit"] or {}
            summary_csv_rows.append({
                "file": item["file"],
                "row_count": item["row_count"],
                "column_count": item["column_count"],
                "null_cells": item["null_cells"],
                "key_column": key_audit.get("column"),
                "key_null_count": key_audit.get("null_count"),
                "key_distinct_count": key_audit.get("distinct_count"),
                "key_duplicate_rows": key_audit.get("duplicate_rows"),
                "target_distribution_json": json.dumps(item["target_distribution"])
                if item["target_distribution"] is not None else None,
            })
        summary_df = pl.DataFrame(summary_csv_rows)
        columns_df = pl.DataFrame(all_columns)
        integrity_df = pl.DataFrame(integrity)
        out_summary = root / "table_summary.csv"
        out_columns = root / "column_profile.csv"
        out_integrity = root / "integrity_check.csv"
        summary_df.write_csv(out_summary)
        columns_df.write_csv(out_columns)
        integrity_df.write_csv(out_integrity)

        report = {
            "project": "Home Credit Risk Intelligence",
            "audit_run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_manifest": f"s3://{BUCKET}/{MANIFEST_KEY}",
            "bucket": BUCKET,
            "integrity": {
                "files_checked": len(integrity),
                "all_files_passed": all(x["size_match"] and x["sha256_match"] for x in integrity),
            },
            "tables": summaries,
            "notes": [
                "CSV files were downloaded to ephemeral runner storage for profiling.",
                "No raw dataset files are stored in the Git repository.",
                "Missing-value counts reflect DuckDB CSV null parsing; sentinel values require a separate semantic audit.",
                "Primary-key duplicate checks are performed only for explicitly configured single-column keys.",
            ],
        }
        out_json = root / "audit_report.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        output_files = [
            ("table_summary.csv", out_summary, "text/csv"),
            ("column_profile.csv", out_columns, "text/csv"),
            ("integrity_check.csv", out_integrity, "text/csv"),
            ("audit_report.json", out_json, "application/json"),
        ]
        for name, path, content_type in output_files:
            for prefix in (f"audit/runs/{run_id}", "audit/latest"):
                s3.upload_file(
                    str(path), BUCKET, f"{prefix}/{name}",
                    ExtraArgs={"ContentType": content_type},
                )
            print(f"Uploaded audit/{name} to run and latest prefixes")

        print(
            f"AUDIT SUCCESS: {len(summaries)} tables profiled; "
            f"{len(integrity)} source files passed size and SHA-256 verification."
        )


if __name__ == "__main__":
    main()
