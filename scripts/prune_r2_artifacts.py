"""Safely prune superseded Home Credit R2 run artifacts.

The default mode is a dry run. Source data and the currently retained latest
artifacts are allow-listed; deletion requires an explicit --apply flag.
"""
from __future__ import annotations

import argparse
import os
from typing import Iterable

import boto3

DEFAULT_BUCKET = "home-credit-risk-data"


def preserve_r2_key(key: str) -> bool:
    """Return True only for source/current artifacts required by the project."""
    return (
        key.startswith("raw/")
        or (key.startswith("processed/") and not key.startswith("processed/runs/"))
        or key == "metadata/ingestion_manifest.json"
        or key.startswith("features/latest/")
        or key.startswith("analysis/latest/")
        or key.startswith("audit/latest/")
        or key.startswith("phase1-audit/latest/")
        or key.startswith("phase1-audit/followup/latest/")
        or key.startswith("phase6/clean-application-benchmark/latest/")
        or key.startswith("phase3/validation/latest/")
        or key.startswith("phase4/frozen/latest/")
        or key.startswith("phase4/reliability/latest/")
    )


def iter_objects(client, bucket: str) -> Iterable[dict]:
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket):
        yield from page.get("Contents", [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Actually delete non-retained objects.")
    parser.add_argument("--bucket", default=os.getenv("R2_BUCKET", DEFAULT_BUCKET))
    args = parser.parse_args()

    endpoint = os.environ.get("R2_ENDPOINT_URL", "").strip()
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    missing = [name for name, value in (
        ("R2_ENDPOINT_URL", endpoint),
        ("AWS_ACCESS_KEY_ID", access_key),
        ("AWS_SECRET_ACCESS_KEY", secret_key),
    ) if not value]
    if missing:
        raise SystemExit("Missing required environment variables: " + ", ".join(missing))
    if not endpoint.startswith("https://"):
        raise SystemExit("R2_ENDPOINT_URL must use HTTPS.")

    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="auto",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )
    objects = list(iter_objects(client, args.bucket))
    retained = [item for item in objects if preserve_r2_key(item["Key"])]
    obsolete = [item for item in objects if not preserve_r2_key(item["Key"])]
    obsolete_bytes = sum(int(item.get("Size", 0)) for item in obsolete)

    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"mode={mode} bucket={args.bucket}")
    print(f"total_objects={len(objects)} retained={len(retained)}")
    print(f"eligible_for_deletion={len(obsolete)} bytes={obsolete_bytes}")
    for item in obsolete[:25]:
        print(f"DELETE_CANDIDATE {item['Key']} ({item.get('Size', 0)} bytes)")
    if len(obsolete) > 25:
        print(f"... {len(obsolete) - 25} additional candidates")

    if not args.apply:
        print("No objects deleted. Re-run with --apply after reviewing the candidates.")
        return

    deleted = 0
    for offset in range(0, len(obsolete), 1000):
        batch = obsolete[offset:offset + 1000]
        response = client.delete_objects(
            Bucket=args.bucket,
            Delete={"Objects": [{"Key": item["Key"]} for item in batch], "Quiet": False},
        )
        errors = response.get("Errors", [])
        if errors:
            raise RuntimeError(f"R2 returned deletion errors: {errors[:10]}")
        deleted += len(batch)
    print(f"deleted_objects={deleted} deleted_bytes={obsolete_bytes}")


if __name__ == "__main__":
    main()
