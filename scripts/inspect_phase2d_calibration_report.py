"""Read-only inspection of the latest Phase 2D calibration audit report from R2."""
from __future__ import annotations
import json
import os
import boto3

def main():
    client=boto3.client("s3",endpoint_url=os.environ["R2_ENDPOINT_URL"],region_name="auto")
    bucket=os.getenv("R2_BUCKET","home-credit-risk-data")
    key="phase2/calibration/latest/calibration_threshold_report.json"
    obj=client.get_object(Bucket=bucket,Key=key)
    report=json.loads(obj["Body"].read())
    print("PHASE2D_REPORT_RUN",report.get("run_id"))
    print("PHASE2D_PROTOCOL",json.dumps(report.get("protocol",{}),sort_keys=True))
    for candidate, data in report.get("candidates",{}).items():
        print("PHASE2D_CANDIDATE",candidate)
        print("PHASE2D_METRICS",json.dumps(data.get("metrics",{}),sort_keys=True))
        print("PHASE2D_THRESHOLDS",json.dumps(data.get("threshold_cost_sensitivity",[]),sort_keys=True))
        repeats=data.get("repeat_level_raw_threshold_sensitivity",[])
        print("PHASE2D_REPEAT_THRESHOLDS",json.dumps(repeats,sort_keys=True))
    print("PHASE2D_DECISION",json.dumps(report.get("decision",{}),sort_keys=True))
    print("PHASE2D_LIMITATIONS",json.dumps(report.get("limitations",[])))
if __name__=="__main__": main()
