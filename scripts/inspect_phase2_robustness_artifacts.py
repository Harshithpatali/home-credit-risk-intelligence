"""Read-only inspection of the latest Phase 2C robustness artifacts in R2."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

PREFIX = "phase2/robustness/latest/"
FILES = ("robustness_report.json", "robustness_oof.parquet", "robustness_segments.parquet")


def main() -> None:
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")

    bucket = os.getenv("R2_BUCKET", "home-credit-risk-data")
    client = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")
    with tempfile.TemporaryDirectory(prefix="hc-phase2c-inspect-") as temp:
        root = Path(temp)
        for name in FILES:
            client.download_file(bucket, PREFIX + name, str(root / name))

        report = json.loads((root / FILES[0]).read_text(encoding="utf-8"))
        oof = pd.read_parquet(root / FILES[1])
        segments = pd.read_parquet(root / FILES[2])

        expected = {
            "SK_ID_CURR", "TARGET",
            *[f"{candidate}_repeat_{i}" for candidate in ("baseline", "reg_lambda_10") for i in range(1, 6)],
            "baseline_mean_probability", "reg_lambda_10_mean_probability",
        }
        missing_columns = sorted(expected - set(oof.columns))
        if missing_columns:
            raise ValueError(f"OOF artifact missing expected columns: {missing_columns}")
        if oof["SK_ID_CURR"].isna().any() or oof["SK_ID_CURR"].duplicated().any():
            raise ValueError("OOF applicant IDs must be non-null and unique.")
        if oof["TARGET"].isna().any() or set(oof["TARGET"].unique()) != {0, 1}:
            raise ValueError("OOF TARGET must be complete and binary.")

        prediction_columns = sorted(expected - {"SK_ID_CURR", "TARGET"})
        pred = oof[prediction_columns].to_numpy(dtype=float)
        if not np.isfinite(pred).all() or (pred < 0).any() or (pred > 1).any():
            raise ValueError("OOF predictions contain non-finite or out-of-range probabilities.")

        summary = {
            "run_id": report.get("run_id"),
            "phase": report.get("phase"),
            "decision": report.get("decision"),
            "protocol": report.get("protocol"),
            "data": report.get("data"),
            "oof": {
                "rows": int(len(oof)),
                "columns": list(oof.columns),
                "target_rate": float(oof["TARGET"].mean()),
                "prediction_range": [float(pred.min()), float(pred.max())],
                "prediction_mean_by_column": {
                    col: float(oof[col].mean()) for col in prediction_columns
                },
                "probability_validation": "passed",
                "unique_applicant_ids": int(oof["SK_ID_CURR"].nunique()),
            },
            "overall_metrics_from_report": report.get("overall_metrics_using_mean_repeated_oof_probability"),
            "calibration_bins_from_report": report.get("calibration_bins_using_mean_repeated_oof_probability"),
            "segment_artifact": {
                "rows": int(len(segments)),
                "columns": list(segments.columns),
                "candidate_counts": segments["candidate"].value_counts().to_dict() if "candidate" in segments else {},
            },
            "artifact_sizes_bytes": {
                name: (root / name).stat().st_size for name in FILES
            },
        }
        print("PHASE2C_R2_ARTIFACT_INSPECTION_BEGIN")
        print(json.dumps(summary, indent=2, sort_keys=True))
        print("PHASE2C_R2_ARTIFACT_INSPECTION_SUCCESS")


if __name__ == "__main__":
    main()
