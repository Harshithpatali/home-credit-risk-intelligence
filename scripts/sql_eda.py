"""SQL-led exploratory analysis of the engineered Home Credit training table."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import duckdb
import polars as pl

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
TEST_KEY = "features/latest/features_test.parquet"


def required_env() -> str:
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL"):
        if not os.getenv(key):
            raise RuntimeError(f"Missing environment variable: {key}")
    return os.environ["R2_ENDPOINT_URL"]


def qid(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def main() -> None:
    s3 = boto3.client("s3", endpoint_url=required_env(), region_name="auto")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    created = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="home-credit-eda-") as temp:
        root = Path(temp)
        train_path, test_path = root / "train.parquet", root / "test.parquet"
        for key, path in ((TRAIN_KEY, train_path), (TEST_KEY, test_path)):
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))
        con = duckdb.connect(":memory:")
        con.execute("SET threads=2")
        con.execute("SET memory_limit='5GB'")
        con.execute(f"CREATE VIEW train AS SELECT * FROM read_parquet('{str(train_path).replace(chr(39), chr(39)*2)}')")
        con.execute(f"CREATE VIEW test AS SELECT * FROM read_parquet('{str(test_path).replace(chr(39), chr(39)*2)}')")
        try:
            train_rows = con.execute("SELECT COUNT(*) FROM train").fetchone()[0]
            test_rows = con.execute("SELECT COUNT(*) FROM test").fetchone()[0]
            target_rows = con.execute("SELECT TARGET, COUNT(*) FROM train GROUP BY TARGET ORDER BY TARGET").fetchall()
            target_counts = {str(int(k)): int(v) for k, v in target_rows}
            total = sum(target_counts.values())
            default_rate = target_counts.get("1", 0) / total if total else None
            schema = con.execute("DESCRIBE train").fetchall()
            numeric = [(r[0], r[1]) for r in schema if r[0] != "TARGET" and r[1].upper().startswith(
                ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "FLOAT", "DOUBLE", "DECIMAL")
            )]
            columns = [r[0] for r in schema]
            null_expr = ", ".join(
                f"COUNT(*) FILTER (WHERE {qid(c)} IS NULL) AS {qid('n' + str(i))}"
                for i, c in enumerate(columns)
            )
            nulls = con.execute(f"SELECT {null_expr} FROM train").fetchone()
            missingness = [
                {"column": c, "null_count": int(nulls[i]), "missing_pct": round(100 * int(nulls[i]) / train_rows, 6)}
                for i, c in enumerate(columns)
            ]
            missingness.sort(key=lambda x: x["missing_pct"], reverse=True)

            association = []
            # SQL computes target-conditioned means and dispersion for all numeric columns in one pass.
            agg = []
            for i, (col, _) in enumerate(numeric):
                c = qid(col)
                for label, expr in (
                    ("mean_0", f"AVG({c}) FILTER (WHERE TARGET=0)"),
                    ("mean_1", f"AVG({c}) FILTER (WHERE TARGET=1)"),
                    ("std_0", f"STDDEV_SAMP({c}) FILTER (WHERE TARGET=0)"),
                    ("std_1", f"STDDEV_SAMP({c}) FILTER (WHERE TARGET=1)"),
                    ("non_null", f"COUNT({c})"),
                ):
                    agg.append(f"{expr} AS {qid('v' + str(i) + '_' + label)}")
            if agg:
                vals = con.execute("SELECT " + ", ".join(agg) + " FROM train").fetchone()
                for i, (col, _) in enumerate(numeric):
                    m0, m1, s0, s1, n = vals[i*5:(i+1)*5]
                    if m0 is None or m1 is None:
                        continue
                    denom = (((s0 or 0) ** 2 + (s1 or 0) ** 2) / 2) ** 0.5
                    smd = (m1 - m0) / denom if denom and denom > 0 else None
                    association.append({
                        "feature": col, "mean_non_default": float(m0),
                        "mean_default": float(m1), "std_non_default": s0,
                        "std_default": s1, "standardized_mean_difference": smd,
                        "non_null_count": int(n),
                    })
            association.sort(key=lambda x: abs(x["standardized_mean_difference"] or 0), reverse=True)

            # Selected categorical columns: only low/moderate cardinality application fields.
            categorical = [(r[0], r[1]) for r in schema if r[1].upper() in ("VARCHAR", "BOOLEAN")]
            cat_profiles = []
            for col, _ in categorical:
                cardinality = con.execute(f"SELECT COUNT(DISTINCT {qid(col)}) FROM train").fetchone()[0]
                if cardinality > 30:
                    continue
                rows = con.execute(
                    f"SELECT CAST({qid(col)} AS VARCHAR), COUNT(*) AS n, "
                    f"AVG(TARGET) AS default_rate FROM train "
                    f"GROUP BY 1 ORDER BY n DESC LIMIT 25"
                ).fetchall()
                cat_profiles.append({"column": col, "cardinality": int(cardinality),
                    "levels": [{"value": v, "count": int(n), "default_rate": float(rate) if rate is not None else None}
                               for v, n, rate in rows]})

            report = {
                "project": "Home Credit Risk Intelligence", "run_id": run_id,
                "created_at_utc": created, "sql_engine": "DuckDB",
                "training_rows": int(train_rows), "test_rows": int(test_rows),
                "feature_columns_including_target": len(schema),
                "target_counts": target_counts, "default_rate": default_rate,
                "numeric_feature_count": len(numeric),
                "categorical_profiles": cat_profiles,
                "methodology": [
                    "All analysis is run against the customer-level engineered training Parquet.",
                    "Target-conditioned numeric summaries are descriptive associations, not causal effects.",
                    "Standardized mean differences are univariate screening diagnostics, not feature-selection decisions.",
                    "Missing values are measured and not imputed during EDA.",
                    "No test labels exist; the test table is used only for row-count and schema checks.",
                ],
            }
            outputs = {
                "eda_report.json": json.dumps(report, indent=2, default=str),
                "missingness.csv": pl.DataFrame(missingness).write_csv(),
                "univariate_target_associations.csv": pl.DataFrame(association).write_csv(),
                "categorical_risk_profiles.json": json.dumps(cat_profiles, indent=2),
            }
            for name, content in outputs.items():
                path = root / name
                path.write_text(content, encoding="utf-8")
                for prefix in (f"analysis/runs/{run_id}", "analysis/latest"):
                    key = f"{prefix}/{name}"
                    s3.upload_file(str(path), BUCKET, key)
                    head = s3.head_object(Bucket=BUCKET, Key=key)
                    if int(head["ContentLength"]) != path.stat().st_size:
                        raise RuntimeError(f"R2 report verification failed: {key}")
            print(f"SQL EDA SUCCESS: train={train_rows:,}, test={test_rows:,}, "
                  f"numeric_features={len(numeric)}, default_rate={default_rate:.6f}")
            print("TOP MISSINGNESS (column, percent):")
            for item in missingness[:20]:
                print(f"  {item['column']}: {item['missing_pct']:.3f}%")
            print("TOP UNIVARIATE ASSOCIATIONS BY ABSOLUTE STANDARDIZED MEAN DIFFERENCE:")
            for item in association[:20]:
                value = item["standardized_mean_difference"]
                print(f"  {item['feature']}: SMD={value:.5f}" if value is not None else f"  {item['feature']}: SMD=NA")
            print("R2 EDA REPORTS VERIFIED: analysis/latest and run-specific reports.")
        finally:
            con.close()


if __name__ == "__main__":
    main()
