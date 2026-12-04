"""Download and validate the audited Phase 2F inference bundle."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import boto3
import joblib

BUCKET=os.getenv("R2_BUCKET","home-credit-risk-data")
BUNDLE_KEY="phase2/finalisation/latest/home_credit_inference_bundle.joblib"
REPORT_KEY="phase2/finalisation/latest/phase2f_finalisation_report.json"
RATIO_NAMES={"CREDIT_TO_INCOME","ANNUITY_TO_INCOME","CREDIT_TO_ANNUITY","GOODS_TO_CREDIT"}

def download_latest_bundle(output_dir:Path)->tuple[Path,Path]:
 required=("AWS_ACCESS_KEY_ID","AWS_SECRET_ACCESS_KEY","R2_ENDPOINT_URL")
 missing=[k for k in required if not os.getenv(k)]
 if missing: raise RuntimeError(f"Missing R2 environment variables: {missing}")
 client=boto3.client("s3",endpoint_url=os.environ["R2_ENDPOINT_URL"],region_name="auto")
 bundle_path=output_dir/"home_credit_inference_bundle.joblib"
 report_path=output_dir/"phase2f_finalisation_report.json"
 client.download_file(BUCKET,BUNDLE_KEY,str(bundle_path))
 client.download_file(BUCKET,REPORT_KEY,str(report_path))
 return bundle_path,report_path

def validate_bundle(bundle_path:Path,report_path:Path)->dict:
 bundle=joblib.load(bundle_path)
 report=json.loads(report_path.read_text(encoding="utf-8"))
 required={"model","calibrator","calibration_method","candidate","feature_columns","feature_count",
           "ratio_features","model_version","status","training_source_sha256"}
 absent=sorted(required-set(bundle))
 if absent: raise ValueError(f"Bundle is missing keys: {absent}")
 columns=bundle["feature_columns"]
 if len(columns)!=bundle["feature_count"] or len(columns)!=len(set(columns)):
  raise ValueError("Feature schema is inconsistent.")
 if bundle["candidate"]=="ratio_enhanced":
  if set(bundle["ratio_features"])!=RATIO_NAMES or not RATIO_NAMES.issubset(set(columns)):
   raise ValueError("Ratio-enhanced bundle does not declare all four engineered ratios.")
 if bundle["calibration_method"]=="sigmoid" and bundle["calibrator"] is None:
  raise ValueError("Sigmoid calibration declared without a calibrator.")
 digest=hashlib.sha256(bundle_path.read_bytes()).hexdigest()
 if report.get("bundle",{}).get("sha256")!=digest:
  raise ValueError("Bundle checksum does not match Phase 2F report.")
 return {"candidate":bundle["candidate"],"feature_count":bundle["feature_count"],
  "calibration_method":bundle["calibration_method"],"bundle_bytes":bundle_path.stat().st_size,
  "bundle_sha256":digest,"report_run_id":report.get("run_id")}
