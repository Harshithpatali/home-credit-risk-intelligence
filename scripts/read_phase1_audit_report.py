"""Read and summarize the latest Phase 1 report from private R2."""
from __future__ import annotations
import json
import os
import boto3

client = boto3.client(
    "s3",
    endpoint_url=os.environ["R2_ENDPOINT_URL"],
    region_name="auto",
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
)
bucket = os.environ.get("R2_BUCKET", "home-credit-risk-data")
obj = client.get_object(Bucket=bucket, Key="phase1-audit/latest/phase1_data_quality_report.json")
report = json.loads(obj["Body"].read())
profiles_obj = client.get_object(Bucket=bucket, Key="phase1-audit/latest/phase1_column_profile.csv")
import csv, io
profiles = list(csv.DictReader(io.StringIO(profiles_obj["Body"].read().decode("utf-8"))))
missing = sorted(
    (r for r in profiles if r.get("null_pct") not in ("", None)),
    key=lambda r: float(r["null_pct"]),
    reverse=True,
)
print("REPORT_RUN_ID:", report.get("run_id"))
print("\nTABLES:")
for r in report.get("tables", []):
    print(json.dumps(r, sort_keys=True))
print("\nTOP_MISSINGNESS (top 40 columns):")
for r in missing[:40]:
    print(json.dumps({k:r.get(k) for k in ("file","column","dtype","null_count","null_pct")}, sort_keys=True))
print("\nDUPLICATE_AUDIT:")
for r in report.get("duplicate_checks", []):
    print(json.dumps(r, sort_keys=True))
print("\nFOREIGN_KEY_AUDIT:")
for r in report.get("foreign_key_checks", []):
    print(json.dumps(r, sort_keys=True))
print("\nSENTINELS:")
for r in report.get("sentinel_candidates", []):
    print(json.dumps(r, sort_keys=True))
print("\nDOMAIN_CHECKS:")
for r in report.get("domain_checks", []):
    print(json.dumps(r, sort_keys=True))
print("\nSOURCE_INTEGRITY_AND_SPLIT:")
for r in report.get("source_integrity", []):
    print(json.dumps(r, sort_keys=True))
print(json.dumps({"application_train_test_id_overlap": report.get("application_train_test_id_overlap")}, sort_keys=True))
