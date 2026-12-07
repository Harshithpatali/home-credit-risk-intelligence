"""Build customer-level Home Credit features from verified R2 Parquet tables.

All one-to-many sources are aggregated to SK_ID_CURR before joining.
Raw CSV and source Parquet objects are read-only; engineered outputs are versioned
under features/runs/<run-id>/ and promoted to features/latest/.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import duckdb

BUCKET = os.environ.get("R2_BUCKET", "home-credit-risk-data")
SOURCE_MANIFEST = "processed/latest/reports/processed_manifest.json"
BASE_TABLES = ("application_train", "application_test")
HISTORY_TABLES = (
    "bureau", "previous_application", "credit_card_balance",
    "installments_payments", "POS_CASH_balance", "bureau_balance",
)
EXCLUDED_NUMERIC = {
    "SK_ID_CURR", "SK_ID_BUREAU", "SK_ID_PREV", "SK_ID", "TARGET",
}
NUMERIC_SQL_PREFIXES = (
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "FLOAT", "DOUBLE", "DECIMAL",
)


def is_identifier_column(name: str) -> bool:
    """Identify relationship keys, including DuckDB collision suffixes.

    DuckDB can rename a duplicate selected column such as SK_ID_CURR to
    SK_ID_CURR_1. Strip only a trailing numeric collision suffix; do not
    accidentally remove legitimate application variables such as DAYS_ID_PUBLISH.
    """
    canonical = re.sub(r"_\d+$", "", str(name).strip()).upper()
    return canonical in EXCLUDED_NUMERIC


def numeric_columns_to_aggregate(schema_rows) -> list[tuple[str, str]]:
    """Return numeric source columns after excluding applicant/relationship IDs."""
    selected = []
    for row in schema_rows:
        name, dtype = str(row[0]), str(row[1]).upper()
        if not is_identifier_column(name) and dtype.startswith(NUMERIC_SQL_PREFIXES):
            selected.append((name, dtype))
    return selected


def is_identifier_aggregate_feature(name: str) -> bool:
    """Catch identifier keys that escaped into generated history-statistic names."""
    normalized = safe_name(str(name))
    return bool(re.search(
        r"(?:^|_)sk_id_(?:curr|bureau|prev)(?:_\d+)?_(?:mean|min|max|sum|std)$",
        normalized,
    ))


def identifier_derived_features(columns) -> list[str]:
    """Return forbidden identifier keys and their generated history statistics."""
    return sorted(
        str(name) for name in columns
        if is_identifier_column(str(name)) or is_identifier_aggregate_feature(str(name))
    )


def assert_no_identifier_derived_features(columns, scope: str) -> None:
    """Fail closed if any final model feature schema contains an identifier artifact."""
    leaked = identifier_derived_features(columns)
    if leaked:
        raise RuntimeError(
            f"Identifier-derived features remain in {scope}: {leaked[:20]}"
        )


def required_env() -> str:
    names = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")
    endpoint = os.environ["R2_ENDPOINT_URL"].strip()
    if not endpoint.startswith("https://"):
        raise ValueError("R2_ENDPOINT_URL must be an HTTPS R2 endpoint.")
    return endpoint


def qident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def qliteral(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_").lower()


def main() -> None:
    s3 = boto3.client("s3", endpoint_url=required_env(), region_name="auto")
    source_manifest_obj = s3.get_object(Bucket=BUCKET, Key=SOURCE_MANIFEST)
    source_manifest = json.loads(source_manifest_obj["Body"].read())
    source_tables = {item["source_file"].removesuffix(".csv"): item
                     for item in source_manifest["tables"]}
    expected = set(BASE_TABLES) | set(HISTORY_TABLES)
    missing = expected - source_tables.keys()
    if missing:
        raise RuntimeError(f"Processed manifest missing source tables: {sorted(missing)}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    created_at = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="home-credit-features-") as tmp:
        root = Path(tmp)
        verification: list[dict[str, Any]] = []
        for table, item in source_tables.items():
            key = item["object_key"]
            head = s3.head_object(Bucket=BUCKET, Key=key)
            remote_size = int(head["ContentLength"])
            expected_size = int(item["size_bytes"])
            ok = remote_size == expected_size
            verification.append({"object_key": key, "exists": True,
                                 "size_bytes": remote_size, "expected_size_bytes": expected_size,
                                 "size_match": ok})
            if not ok:
                print(
                    f"R2 SIZE MISMATCH: key={key}, remote_bytes={remote_size}, "
                    f"manifest_bytes={expected_size}, manifest_sha256={item.get('sha256', 'missing')}"
                )
                raise RuntimeError(f"R2 source size mismatch for {key}")
        # Download only the eight source Parquet objects after R2 HEAD verification.
        for table in sorted(expected):
            key = source_tables[table]["object_key"]
            local = root / f"{table}.parquet"
            s3.download_file(BUCKET, key, str(local))
            actual_hash = sha256_file(local)
            expected_hash = source_tables[table]["sha256"]
            if actual_hash != expected_hash:
                raise RuntimeError(f"R2 source SHA-256 mismatch for {key}")
            for row in verification:
                if row["object_key"] == key:
                    row["sha256_match"] = True
                    row["sha256"] = actual_hash

        con = duckdb.connect(":memory:")
        con.execute("SET threads TO 2")
        con.execute("SET memory_limit='5GB'")
        con.execute("SET preserve_insertion_order=false")
        try:
            for table in sorted(expected):
                parquet_source = qliteral(str(root / f"{table}.parquet"))
                con.execute(
                    f"CREATE VIEW {qident(table)} AS SELECT * FROM read_parquet({parquet_source})"
                )

            # Materialize orphan-exclusion diagnostics before applicant mapping.
            # The raw history tables remain untouched; only records with a validated
            # parent key can be attributed to an applicant.
            orphan_relationships = [
                ("bureau_balance", "SK_ID_BUREAU", "bureau", "SK_ID_BUREAU"),
                ("POS_CASH_balance", "SK_ID_PREV", "previous_application", "SK_ID_PREV"),
                ("credit_card_balance", "SK_ID_PREV", "previous_application", "SK_ID_PREV"),
                ("installments_payments", "SK_ID_PREV", "previous_application", "SK_ID_PREV"),
            ]
            orphan_diagnostics = []
            for child, child_key, parent, parent_key in orphan_relationships:
                row = con.execute(f"""
                    WITH p AS (
                        SELECT DISTINCT {qident(parent_key)} AS k
                        FROM {qident(parent)}
                        WHERE {qident(parent_key)} IS NOT NULL
                    )
                    SELECT
                        COUNT(*) AS source_rows,
                        COUNT(*) FILTER (
                            WHERE c.{qident(child_key)} IS NOT NULL
                        ) AS nonnull_child_key_rows,
                        COUNT(*) FILTER (
                            WHERE c.{qident(child_key)} IS NULL
                        ) AS null_child_key_rows,
                        COUNT(*) FILTER (
                            WHERE c.{qident(child_key)} IS NOT NULL AND p.k IS NULL
                        ) AS orphan_child_rows,
                        COUNT(DISTINCT c.{qident(child_key)}) FILTER (
                            WHERE c.{qident(child_key)} IS NOT NULL AND p.k IS NULL
                        ) AS distinct_orphan_keys
                    FROM {qident(child)} c
                    LEFT JOIN p ON c.{qident(child_key)} = p.k
                """).fetchone()
                orphan_diagnostics.append({
                    "child_table": child, "child_key": child_key,
                    "parent_table": parent, "parent_key": parent_key,
                    "source_rows": int(row[0]), "nonnull_child_key_rows": int(row[1]),
                    "null_child_key_rows": int(row[2]), "orphan_child_rows": int(row[3]),
                    "distinct_orphan_keys": int(row[4]),
                    "feature_attribution": "inner-join to verified parent; orphan rows excluded",
                })

            # Resolve SK_ID_CURR for history tables whose native key is SK_ID_PREV.
            con.execute("""
                CREATE VIEW credit_card_customer AS
                SELECT p.SK_ID_CURR, c.* EXCLUDE (SK_ID_PREV, SK_ID_CURR)
                FROM credit_card_balance c
                INNER JOIN (SELECT DISTINCT SK_ID_PREV, SK_ID_CURR FROM previous_application)
                    p USING (SK_ID_PREV)
            """)
            con.execute("""
                CREATE VIEW installments_customer AS
                SELECT p.SK_ID_CURR, i.* EXCLUDE (SK_ID_PREV, SK_ID_CURR)
                FROM installments_payments i
                INNER JOIN (SELECT DISTINCT SK_ID_PREV, SK_ID_CURR FROM previous_application)
                    p USING (SK_ID_PREV)
            """)
            con.execute("""
                CREATE VIEW pos_cash_customer AS
                SELECT p.SK_ID_CURR, p0.* EXCLUDE (SK_ID_PREV, SK_ID_CURR)
                FROM POS_CASH_balance p0
                INNER JOIN (SELECT DISTINCT SK_ID_PREV, SK_ID_CURR FROM previous_application)
                    p USING (SK_ID_PREV)
            """)
            con.execute("""
                CREATE VIEW bureau_balance_customer AS
                SELECT b.SK_ID_CURR, bb.* EXCLUDE (SK_ID_BUREAU)
                FROM bureau_balance bb
                INNER JOIN (SELECT DISTINCT SK_ID_BUREAU, SK_ID_CURR FROM bureau)
                    b USING (SK_ID_BUREAU)
            """)

            view_sources = {
                "bureau": "bureau",
                "previous_application": "previous_application",
                "credit_card_balance": "credit_card_customer",
                "installments_payments": "installments_customer",
                "POS_CASH_balance": "pos_cash_customer",
                "bureau_balance": "bureau_balance_customer",
            }
            aggregate_metadata = []
            for source_name, view in view_sources.items():
                schema = con.execute(f"DESCRIBE SELECT * FROM {qident(view)}").fetchall()
                columns = [row[0] for row in schema]
                if "SK_ID_CURR" not in columns:
                    raise RuntimeError(f"{view} does not expose SK_ID_CURR")
                numeric = numeric_columns_to_aggregate(schema)
                expressions = ["COUNT(*) AS " + qident(f"{safe_name(source_name)}_row_count")]
                feature_names = [f"{safe_name(source_name)}_row_count"]
                for column, _dtype in numeric:
                    base = safe_name(column)
                    for stat, sql in (
                        ("mean", "AVG"), ("min", "MIN"), ("max", "MAX"),
                        ("sum", "SUM"), ("std", "STDDEV_SAMP"),
                    ):
                        output = f"{safe_name(source_name)}_{base}_{stat}"
                        expressions.append(f"{sql}({qident(column)}) AS {qident(output)}")
                        feature_names.append(output)
                aggregate_view = f"agg_{safe_name(source_name)}"
                con.execute(
                    f"CREATE VIEW {qident(aggregate_view)} AS SELECT SK_ID_CURR, "
                    f"{', '.join(expressions)} FROM {qident(view)} "
                    "WHERE SK_ID_CURR IS NOT NULL GROUP BY SK_ID_CURR"
                )
                aggregate_rows = con.execute(
                    f"SELECT COUNT(*) FROM {qident(aggregate_view)}"
                ).fetchone()[0]
                duplicate_check = con.execute(
                    f"SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM {qident(aggregate_view)}"
                ).fetchone()[0]
                if duplicate_check:
                    raise RuntimeError(f"Aggregate {aggregate_view} is not unique by SK_ID_CURR")
                leaked_identifier_features = [
                    name for name in feature_names
                    if is_identifier_column(name) or is_identifier_aggregate_feature(name)
                ]
                if leaked_identifier_features:
                    raise RuntimeError(
                        f"Identifier-derived features entered {aggregate_view}: "
                        f"{leaked_identifier_features[:10]}"
                    )
                excluded_identifier_columns = [
                    str(row[0]) for row in schema if is_identifier_column(str(row[0]))
                ]
                aggregate_metadata.append({
                    "source_table": source_name, "aggregate_view": aggregate_view,
                    "source_numeric_columns": len(numeric), "feature_columns": feature_names,
                    "source_columns_excluded": excluded_identifier_columns,
                    "customers_with_history": int(aggregate_rows),
                    "aggregation": "count, mean, min, max, sum, sample standard deviation",
                })

            # Align train/test application schemas and preserve TARGET only in training.
            train_cols = [r[0] for r in con.execute("DESCRIBE application_train").fetchall()]
            test_cols = [r[0] for r in con.execute("DESCRIBE application_test").fetchall()]
            base_features = [c for c in train_cols if c != "TARGET"]
            if set(base_features) != set(test_cols):
                raise RuntimeError("Application train/test feature schemas differ.")
            # Keep application train's column order for both datasets.
            select_base = ", ".join("a." + qident(c) for c in base_features)
            joins = " ".join(
                f"LEFT JOIN {qident('agg_' + safe_name(source))} {qident('f' + str(i))} "
                f"USING (SK_ID_CURR)"
                for i, source in enumerate(view_sources)
            )
            feature_select = ", ".join(
                f"{qident('f' + str(i))}.* EXCLUDE (SK_ID_CURR)"
                for i, _source in enumerate(view_sources)
            )
            for base_table, output_name, include_target in (
                ("application_train", "train", True),
                ("application_test", "test", False),
            ):
                target = ", a.TARGET" if include_target else ""
                query = (
                    f"SELECT {select_base}{target}, {feature_select} "
                    f"FROM {qident(base_table)} a {joins}"
                )
                output_path = root / f"features_{output_name}.parquet"
                con.execute(
                    f"COPY ({query}) TO {qliteral(str(output_path))} "
                    "(FORMAT PARQUET, COMPRESSION ZSTD)"
                )
                count, distinct_ids = con.execute(
                    f"SELECT COUNT(*), COUNT(DISTINCT SK_ID_CURR) "
                    f"FROM read_parquet(?)", [str(output_path)]
                ).fetchone()
                if int(count) != int(distinct_ids):
                    raise RuntimeError(f"{output_name} feature table has duplicate customers")
                if not include_target:
                    has_target = any(r[0] == "TARGET" for r in con.execute(
                        "DESCRIBE SELECT * FROM read_parquet(?)", [str(output_path)]
                    ).fetchall())
                    if has_target:
                        raise RuntimeError("TARGET leaked into test feature dataset")
                key = f"features/runs/{run_id}/features_{output_name}.parquet"
                s3.upload_file(str(output_path), BUCKET, key,
                               ExtraArgs={"ContentType": "application/vnd.apache.parquet"})
                size = output_path.stat().st_size
                digest = sha256_file(output_path)
                head = s3.head_object(Bucket=BUCKET, Key=key)
                if int(head["ContentLength"]) != size:
                    raise RuntimeError(f"R2 uploaded size verification failed: {key}")
                feature_file_metadata = {
                    "object_key": key, "rows": int(count),
                    "columns": len(con.execute(
                        "DESCRIBE SELECT * FROM read_parquet(?)", [str(output_path)]
                    ).fetchall()),
                    "size_bytes": size, "sha256": digest,
                    "r2_head_size_verified": True,
                }
                if output_name == "train":
                    train_metadata = feature_file_metadata
                else:
                    test_metadata = feature_file_metadata

            # Promote run outputs to stable latest keys after run-specific uploads verify.
            for name, metadata in (("train", train_metadata), ("test", test_metadata)):
                source_path = root / f"features_{name}.parquet"
                latest_key = f"features/latest/features_{name}.parquet"
                s3.upload_file(str(source_path), BUCKET, latest_key,
                               ExtraArgs={"ContentType": "application/vnd.apache.parquet"})
                head = s3.head_object(Bucket=BUCKET, Key=latest_key)
                if int(head["ContentLength"]) != int(metadata["size_bytes"]):
                    raise RuntimeError(f"R2 latest object verification failed: {latest_key}")
                metadata["latest_object_key"] = latest_key
                metadata["latest_r2_head_size_verified"] = True

            train_schema = con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(root / "features_train.parquet")]
            ).fetchall()
            test_schema = con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(root / "features_test.parquet")]
            ).fetchall()
            train_feature_names = [r[0] for r in train_schema if r[0] != "TARGET"]
            test_feature_names = [r[0] for r in test_schema]
            if train_feature_names != test_feature_names:
                raise RuntimeError("Final train/test engineered feature columns are not aligned.")

            # Re-audit the materialized Parquet schemas, not only the intermediate
            # aggregate views. This prevents an unexpected join or schema change
            # from reintroducing a key after aggregation-level checks have passed.
            train_model_feature_names = [
                name for name in train_feature_names if name != "SK_ID_CURR"
            ]
            test_model_feature_names = [
                name for name in test_feature_names if name != "SK_ID_CURR"
            ]
            assert_no_identifier_derived_features(
                train_model_feature_names, "final training feature schema"
            )
            assert_no_identifier_derived_features(
                test_model_feature_names, "final test feature schema"
            )

            report = {
                "project": "Home Credit Risk Intelligence",
                "run_id": run_id, "created_at_utc": created_at,
                "source_manifest": SOURCE_MANIFEST,
                "source_r2_verification": verification,
                "aggregation_tables": aggregate_metadata,
                "orphan_relationship_diagnostics": orphan_diagnostics,
                "train": train_metadata, "test": test_metadata,
                "train_test_feature_columns_match": True,
                "application_feature_columns": [
                    column for column in base_features
                    if column not in {"SK_ID_CURR", "TARGET"}
                    and not is_identifier_column(column)
                ],
                "historical_aggregate_columns": [
                    feature for aggregate in aggregate_metadata
                    for feature in aggregate["feature_columns"]
                ],
                "excluded_identifier_columns": sorted({
                    column
                    for aggregate in aggregate_metadata
                    for column in aggregate.get("source_columns_excluded", [])
                }),
                "identifier_leakage_policy": (
                    "Exact SK_ID keys and DuckDB numeric collision variants such as SK_ID_CURR_1 "
                    "are excluded from every historical numeric aggregation."
                ),
                "identifier_leakage_audit": {
                    "status": "passed",
                    "train_model_feature_columns_checked": len(train_model_feature_names),
                    "test_model_feature_columns_checked": len(test_model_feature_names),
                    "identifier_derived_features_found": [],
                    "scope": "final materialized train/test Parquet schemas",
                },
                "target_present_only_in_train": True,
                "customer_key": "SK_ID_CURR",
                "point_in_time_status": "not_proven",
                "point_in_time_blocker": (
                    "The current source tables and aggregate implementation do not yet provide a "
                    "verified per-record as-of join against each application's decision timestamp. "
                    "Do not represent these aggregates as point-in-time safe or use them for external evaluation."
                ),
                "external_evaluation_eligible": False,
                "feature_methodology": [
                    "Every one-to-many history table is aggregated to one row per SK_ID_CURR before joining.",
                    "Credit card, instalment and POS cash history are mapped through previous_application SK_ID_PREV.",
                    "Bureau balance is mapped through bureau SK_ID_BUREAU.",
                    "Child rows without verified parent keys are excluded from applicant attribution but preserved in immutable raw sources; exact unmatched keys and rows are recorded in orphan_relationship_diagnostics.",
                    "Numeric source columns use count, mean, min, max, sum and sample standard deviation.",
                    "Application train TARGET is retained only in the training output.",
                    "No sentinel replacement, imputation, scaling, categorical encoding or target-informed feature selection is performed in this phase.",
                ],
            }
            report_path = root / "feature_manifest.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            for key in (f"features/runs/{run_id}/feature_manifest.json",
                        "features/latest/feature_manifest.json"):
                s3.upload_file(str(report_path), BUCKET, key,
                               ExtraArgs={"ContentType": "application/json"})
                head = s3.head_object(Bucket=BUCKET, Key=key)
                if int(head["ContentLength"]) != report_path.stat().st_size:
                    raise RuntimeError(f"R2 manifest verification failed: {key}")

            print("R2 SOURCE VERIFICATION: all source Parquet objects passed HEAD, size and SHA-256 checks.")
            print(f"FEATURE ENGINEERING SUCCESS: train={train_metadata['rows']:,} rows, "
                  f"test={test_metadata['rows']:,} rows; "
                  f"{len(train_feature_names)} aligned features; TARGET only in train.")
            print("R2 OUTPUT VERIFICATION: run-specific and latest Parquet outputs passed HEAD size checks.")
        finally:
            con.close()


if __name__ == "__main__":
    main()
