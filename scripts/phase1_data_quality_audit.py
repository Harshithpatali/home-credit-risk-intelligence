"""Comprehensive Phase 1 quality audit of the original Home Credit CSV sources.

Reads immutable raw objects from R2 on an ephemeral GitHub Actions runner.
Produces evidence only: this stage does not clean or overwrite source data.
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
MODELLING_TABLES = {
    "application_train.csv", "application_test.csv", "bureau.csv",
    "bureau_balance.csv", "credit_card_balance.csv", "installments_payments.csv",
    "POS_CASH_balance.csv", "previous_application.csv",
}
ALL_EXPECTED = MODELLING_TABLES | {"HomeCredit_columns_description.csv", "sample_submission.csv"}
PRIMARY_KEYS = {
    "application_train.csv": "SK_ID_CURR",
    "application_test.csv": "SK_ID_CURR",
    "bureau.csv": "SK_ID_BUREAU",
    "previous_application.csv": "SK_ID_PREV",
}
# Explicit relationships from the source schema. Counts are evaluated as anti-joins.
FOREIGN_KEYS = [
    ("bureau.csv", "SK_ID_CURR", "application_train.csv", "SK_ID_CURR"),
    ("bureau.csv", "SK_ID_CURR", "application_test.csv", "SK_ID_CURR"),
    ("bureau_balance.csv", "SK_ID_BUREAU", "bureau.csv", "SK_ID_BUREAU"),
    ("previous_application.csv", "SK_ID_CURR", "application_train.csv", "SK_ID_CURR"),
    ("previous_application.csv", "SK_ID_CURR", "application_test.csv", "SK_ID_CURR"),
    ("POS_CASH_balance.csv", "SK_ID_PREV", "previous_application.csv", "SK_ID_PREV"),
    ("credit_card_balance.csv", "SK_ID_PREV", "previous_application.csv", "SK_ID_PREV"),
    ("installments_payments.csv", "SK_ID_PREV", "previous_application.csv", "SK_ID_PREV"),
]
DOMAIN_COLUMNS = {
    "application_train.csv": {
        "TARGET": (0, 1), "CNT_CHILDREN": (0, None), "AMT_INCOME_TOTAL": (0, None),
        "AMT_CREDIT": (0, None), "AMT_ANNUITY": (0, None), "AMT_GOODS_PRICE": (0, None),
        "DAYS_BIRTH": (None, 0), "DAYS_EMPLOYED": (None, 0),
        "DAYS_REGISTRATION": (None, 0), "DAYS_ID_PUBLISH": (None, 0),
    },
    "application_test.csv": {
        "CNT_CHILDREN": (0, None), "AMT_INCOME_TOTAL": (0, None),
        "AMT_CREDIT": (0, None), "AMT_ANNUITY": (0, None), "AMT_GOODS_PRICE": (0, None),
        "DAYS_BIRTH": (None, 0), "DAYS_EMPLOYED": (None, 0),
        "DAYS_REGISTRATION": (None, 0), "DAYS_ID_PUBLISH": (None, 0),
    },
}
SENTINELS = {
    "application_train.csv": {"DAYS_EMPLOYED": [365243]},
    "application_test.csv": {"DAYS_EMPLOYED": [365243]},
}


def qid(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def qlit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_env() -> str:
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))
    endpoint = os.environ["R2_ENDPOINT_URL"].strip()
    if not endpoint.startswith("https://"):
        raise ValueError("R2_ENDPOINT_URL must use HTTPS.")
    return endpoint


def main() -> None:
    s3 = boto3.client("s3", endpoint_url=required_env(), region_name="auto")
    manifest = json.loads(s3.get_object(Bucket=BUCKET, Key=MANIFEST_KEY)["Body"].read())
    entries = {item["key"].split("/", 1)[-1]: item for item in manifest.get("files", [])}
    missing = ALL_EXPECTED - entries.keys()
    if missing:
        raise RuntimeError(f"Ingestion manifest is missing: {sorted(missing)}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    created_at = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="home-credit-phase1-") as temp:
        root = Path(temp)
        con = duckdb.connect(":memory:")
        con.execute("SET threads=2")
        con.execute("SET memory_limit='5GB'")
        con.execute("SET preserve_insertion_order=false")
        integrity: list[dict[str, Any]] = []
        table_rows: list[dict[str, Any]] = []
        column_rows: list[dict[str, Any]] = []
        duplicate_rows: list[dict[str, Any]] = []
        sentinel_rows: list[dict[str, Any]] = []
        domain_rows: list[dict[str, Any]] = []
        fk_rows: list[dict[str, Any]] = []
        try:
            for filename in sorted(ALL_EXPECTED):
                item = entries[filename]
                path = root / filename
                print(f"Downloading and verifying {filename}")
                s3.download_file(BUCKET, item["key"], str(path))
                actual_size = path.stat().st_size
                actual_hash = sha256(path)
                size_ok = actual_size == int(item["size_bytes"])
                hash_ok = actual_hash == item["sha256"]
                integrity.append({
                    "file": filename, "object_key": item["key"],
                    "size_bytes": actual_size, "size_match": size_ok,
                    "sha256_match": hash_ok,
                })
                if not (size_ok and hash_ok):
                    raise RuntimeError(f"Source integrity failure: {filename}")
                if filename not in MODELLING_TABLES:
                    continue
                csv_path = str(path).replace("'", "''")
                view = "t_" + filename.replace(".", "_").replace("-", "_")
                con.execute(
                    f"CREATE VIEW {qid(view)} AS SELECT * FROM read_csv_auto("
                    f"{qlit(csv_path)}, sample_size=50000, ignore_errors=false)"
                )
                schemas = con.execute(f"DESCRIBE SELECT * FROM {qid(view)}").fetchall()
                cols = [(r[0], r[1]) for r in schemas]
                names = {name for name, _ in cols}
                row_count = int(con.execute(f"SELECT COUNT(*) FROM {qid(view)}").fetchone()[0])
                null_expr = ", ".join(
                    f"COUNT(*) FILTER (WHERE {qid(name)} IS NULL)" for name, _ in cols
                )
                null_counts = con.execute(f"SELECT {null_expr} FROM {qid(view)}").fetchone()
                null_cells = 0
                for (name, dtype), raw_nulls in zip(cols, null_counts):
                    n = int(raw_nulls or 0)
                    null_cells += n
                    column_rows.append({
                        "file": filename, "column": name, "dtype": dtype,
                        "null_count": n, "null_pct": round(100*n/row_count, 6) if row_count else 0,
                    })

                full_dupes = int(con.execute(
                    f"SELECT (SELECT COUNT(*) FROM {qid(view)}) - "
                    f"(SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {qid(view)}))"
                ).fetchone()[0])
                duplicate_rows.append({
                    "file": filename, "duplicate_definition": "exact full-row duplicates",
                    "key": None, "duplicate_rows": full_dupes, "null_key_rows": None,
                    "distinct_key_count": None,
                })
                key = PRIMARY_KEYS.get(filename)
                if key:
                    if key not in names:
                        raise RuntimeError(f"Missing expected primary key {key} in {filename}")
                    null_key, distinct_key = con.execute(
                        f"SELECT COUNT(*) FILTER (WHERE {qid(key)} IS NULL), "
                        f"COUNT(DISTINCT {qid(key)}) FROM {qid(view)}"
                    ).fetchone()
                    duplicate_key_rows = max(row_count - int(null_key) - int(distinct_key), 0)
                    duplicate_rows.append({
                        "file": filename, "duplicate_definition": "duplicate primary-key rows",
                        "key": key, "duplicate_rows": duplicate_key_rows,
                        "null_key_rows": int(null_key), "distinct_key_count": int(distinct_key),
                    })

                numeric = [(name, dtype) for name, dtype in cols if any(
                    token in dtype.upper() for token in ("INT", "FLOAT", "DOUBLE", "DECIMAL")
                )]
                for name, dtype in numeric:
                    c = qid(name)
                    stats = con.execute(
                        f"SELECT MIN(TRY_CAST({c} AS DOUBLE)), "
                        f"approx_quantile(TRY_CAST({c} AS DOUBLE), [0.01,0.25,0.5,0.75,0.99]), "
                        f"MAX(TRY_CAST({c} AS DOUBLE)), "
                        f"COUNT(*) FILTER (WHERE TRY_CAST({c} AS DOUBLE)<0), "
                        f"COUNT(*) FILTER (WHERE TRY_CAST({c} AS DOUBLE)=0), "
                        f"COUNT(*) FILTER (WHERE NOT isfinite(TRY_CAST({c} AS DOUBLE)) "
                        f"AND TRY_CAST({c} AS DOUBLE) IS NOT NULL) "
                        f"FROM {qid(view)}"
                    ).fetchone()
                    qs = stats[1] or [None] * 5
                    column_rows[-len(cols) + 0] if False else None
                    # Store distribution fields separately to keep the column profile one row per field.
                    column_rows.append({
                        "file": filename, "column": name, "dtype": dtype,
                        "null_count": None, "null_pct": None,
                        "min": stats[0], "p01": qs[0], "p25": qs[1], "median": qs[2],
                        "p75": qs[3], "p99": qs[4], "max": stats[2],
                        "negative_count": int(stats[3] or 0), "zero_count": int(stats[4] or 0),
                        "non_finite_count": int(stats[5] or 0),
                    })
                for name, allowed in DOMAIN_COLUMNS.get(filename, {}).items():
                    if name not in names:
                        continue
                    lower, upper = allowed
                    condition = []
                    if lower is not None:
                        condition.append(f"TRY_CAST({qid(name)} AS DOUBLE) < {lower}")
                    if upper is not None:
                        condition.append(f"TRY_CAST({qid(name)} AS DOUBLE) > {upper}")
                    if condition:
                        invalid = int(con.execute(
                            f"SELECT COUNT(*) FROM {qid(view)} WHERE "
                            f"TRY_CAST({qid(name)} AS DOUBLE) IS NOT NULL AND "
                            f"({' OR '.join(condition)})"
                        ).fetchone()[0])
                        domain_rows.append({
                            "file": filename, "column": name, "rule": f"within [{lower}, {upper}]",
                            "violating_rows": invalid,
                        })
                for name, values in SENTINELS.get(filename, {}).items():
                    if name in names:
                        for value in values:
                            count = int(con.execute(
                                f"SELECT COUNT(*) FROM {qid(view)} WHERE {qid(name)} = {value}"
                            ).fetchone()[0])
                            sentinel_rows.append({
                                "file": filename, "column": name, "candidate_value": value,
                                "count": count, "pct_of_rows": round(100*count/row_count, 6) if row_count else 0,
                                "treatment": "investigate semantics; do not replace automatically",
                            })

                target = None
                if filename == "application_train.csv":
                    target = {str(k): int(v) for k, v in con.execute(
                        f"SELECT TARGET, COUNT(*) FROM {qid(view)} GROUP BY TARGET ORDER BY TARGET"
                    ).fetchall()}
                table_rows.append({
                    "file": filename, "rows": row_count, "columns": len(cols),
                    "null_cells": null_cells, "exact_duplicate_rows": full_dupes,
                    # Encode class counts as JSON text to keep the CSV strictly tabular.
                    "target_distribution": json.dumps(target, sort_keys=True) if target is not None else None,
                })
                print(f"PROFILED {filename}: {row_count:,} rows, {len(cols)} columns, {full_dupes:,} exact duplicate rows")

            # Foreign-key checks: test rows are checked against the union of train and test IDs
            # where the referenced entity is the applicant population.
            view_name = lambda f: "t_" + f.replace(".", "_").replace("-", "_")
            for child, child_key, parent, parent_key in FOREIGN_KEYS:
                cv, pv = view_name(child), view_name(parent)
                parent_union = (
                    f"(SELECT {qid(parent_key)} FROM {qid(view_name('application_train.csv'))} "
                    f"UNION SELECT {qid(parent_key)} FROM {qid(view_name('application_test.csv'))})"
                    if parent == "application_train.csv" else qid(pv)
                )
                if child_key not in {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {qid(cv)}").fetchall()}:
                    continue
                fk = con.execute(
                    f"SELECT COUNT(*) FILTER (WHERE c.{qid(child_key)} IS NULL), "
                    f"COUNT(*) FILTER (WHERE c.{qid(child_key)} IS NOT NULL AND p.k IS NULL) "
                    f"FROM {qid(cv)} c LEFT JOIN "
                    f"(SELECT DISTINCT {qid(parent_key)} AS k FROM {parent_union}) p "
                    f"ON c.{qid(child_key)}=p.k"
                ).fetchone()
                fk_rows.append({
                    "child_table": child, "child_key": child_key,
                    "parent_table": parent, "parent_key": parent_key,
                    "null_child_keys": int(fk[0] or 0), "orphan_rows": int(fk[1] or 0),
                })

            train_view = qid(view_name("application_train.csv"))
            test_view = qid(view_name("application_test.csv"))
            overlap = int(con.execute(
                f"SELECT COUNT(*) FROM (SELECT SK_ID_CURR FROM {train_view} "
                f"INTERSECT SELECT SK_ID_CURR FROM {test_view})"
            ).fetchone()[0])
            integrity.append({"check": "application_train_test_id_overlap",
                              "overlapping_applicant_ids": overlap, "passed": overlap == 0})

        finally:
            con.close()

        # Convert heterogeneous column profile rows into a stable CSV schema.
        column_frame = pl.DataFrame(column_rows, infer_schema_length=None)
        outputs = {
            "phase1_table_summary.csv": pl.DataFrame(table_rows, infer_schema_length=None),
            "phase1_column_profile.csv": column_frame,
            "phase1_duplicate_audit.csv": pl.DataFrame(duplicate_rows, infer_schema_length=None),
            "phase1_sentinel_audit.csv": pl.DataFrame(sentinel_rows, infer_schema_length=None),
            "phase1_domain_checks.csv": pl.DataFrame(domain_rows, infer_schema_length=None),
            "phase1_foreign_key_audit.csv": pl.DataFrame(fk_rows, infer_schema_length=None),
            "phase1_integrity.csv": pl.DataFrame(integrity, infer_schema_length=None),
        }
        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "1 - Full raw data quality audit",
            "run_id": run_id, "created_at_utc": created_at,
            "source_manifest": f"s3://{BUCKET}/{MANIFEST_KEY}",
            "source_integrity": integrity,
            "tables": table_rows,
            "duplicate_checks": duplicate_rows,
            "sentinel_candidates": sentinel_rows,
            "domain_checks": domain_rows,
            "foreign_key_checks": fk_rows,
            "application_train_test_id_overlap": overlap,
            "cleaning_policy": [
                "No source rows or columns are modified by this audit.",
                "Only exact duplicate records should be considered for removal after key and business-event review.",
                "Repeated historical records are not duplicates merely because applicant or previous-loan IDs repeat.",
                "Extreme financial values are flagged for investigation, not automatically clipped or removed.",
                "DAYS_EMPLOYED=365243 is reported as a semantic sentinel candidate; no replacement is applied.",
                "Missingness is quantified before selecting imputation or feature-exclusion policies.",
                "Foreign-key orphan counts are evidence for investigation; do not silently drop rows.",
            ],
            "limitations": [
                "Approximate quantiles are used for scalable distribution profiling.",
                "Domain rules are intentionally limited to well-understood fields; other columns require dictionary-led semantic review.",
                "Raw source CSVs are downloaded only to ephemeral runner storage; reports are written to R2.",
            ],
        }
        json_path = root / "phase1_data_quality_report.json"
        json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        outputs["phase1_data_quality_report.json"] = None
        for name, frame in outputs.items():
            if frame is not None:
                frame.write_csv(root / name)
        for name in outputs:
            path = json_path if name.endswith(".json") else root / name
            content_type = "application/json" if name.endswith(".json") else "text/csv"
            for prefix in (f"phase1-audit/runs/{run_id}", "phase1-audit/latest"):
                s3.upload_file(str(path), BUCKET, f"{prefix}/{name}",
                               ExtraArgs={"ContentType": content_type})
            head = s3.head_object(Bucket=BUCKET, Key=f"phase1-audit/latest/{name}")
            if int(head["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 output verification failed for {name}")
            print(f"Uploaded and verified phase1-audit/{name}")
        print(
            f"PHASE 1 AUDIT SUCCESS: {len(table_rows)} modelling tables; "
            f"{len(column_rows)} column profile records; {len(fk_rows)} relationship checks; "
            f"application train/test overlap={overlap:,}."
        )


if __name__ == "__main__":
    main()
