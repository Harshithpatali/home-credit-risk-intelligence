"""Download the Home Credit competition data and upload raw CSVs to Cloudflare R2.

Credentials are supplied only through environment variables by GitHub Actions.
The Kaggle archive and extracted files live on the ephemeral runner, not in Git.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import boto3
from boto3.s3.transfer import TransferConfig

COMPETITION = "home-credit-default-risk"
BUCKET = os.environ.get("R2_BUCKET", "home-credit-risk-data")
EXPECTED_FILES = {
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
    "POS_CASH_balance.csv",
    "previous_application.csv",
    "HomeCredit_columns_description.csv",
    "sample_submission.csv",
}


def require_environment() -> str:
    required = (
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "R2_ENDPOINT_URL",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    endpoint = os.environ["R2_ENDPOINT_URL"].strip()
    if not endpoint.startswith("https://"):
        raise ValueError("R2_ENDPOINT_URL must be the HTTPS S3 endpoint for your Cloudflare account.")
    return endpoint


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_csvs(archive: Path, destination: Path) -> dict[str, Path]:
    extracted: dict[str, Path] = {}
    with zipfile.ZipFile(archive) as zf:
        members = {
            PurePosixPath(info.filename).name: info
            for info in zf.infolist()
            if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() == ".csv"
        }

        missing = EXPECTED_FILES - members.keys()
        if missing:
            raise RuntimeError(
                "The Kaggle archive is missing expected CSV files: "
                + ", ".join(sorted(missing))
            )

        for filename in sorted(EXPECTED_FILES):
            info = members[filename]
            # Reject path traversal and extract each expected CSV by basename only.
            target = (destination / filename).resolve()
            if destination.resolve() not in target.parents:
                raise RuntimeError(f"Unsafe archive path for {filename}")

            print(f"Extracting {filename} ({info.file_size:,} bytes)")
            with zf.open(info) as source, target.open("wb") as output:
                while chunk := source.read(8 * 1024 * 1024):
                    output.write(chunk)
            extracted[filename] = target

    return extracted


def main() -> None:
    endpoint = require_environment()

    with tempfile.TemporaryDirectory(prefix="home-credit-") as temp_dir:
        workdir = Path(temp_dir)
        download_dir = workdir / "download"
        data_dir = workdir / "csv"
        download_dir.mkdir()
        data_dir.mkdir()

        print(f"Downloading Kaggle competition: {COMPETITION}")
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                COMPETITION,
                "-p",
                str(download_dir),
                "--force",
            ],
            check=True,
        )

        archives = list(download_dir.glob("*.zip"))
        if len(archives) != 1:
            raise RuntimeError(
                f"Expected exactly one Kaggle ZIP archive, found {len(archives)}"
            )

        archive = archives[0]
        print(f"Downloaded archive: {archive.stat().st_size:,} bytes")
        files = safe_extract_csvs(archive, data_dir)

        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="auto",
        )
        transfer_config = TransferConfig(
            multipart_threshold=64 * 1024 * 1024,
            multipart_chunksize=64 * 1024 * 1024,
            max_concurrency=4,
            use_threads=True,
        )

        manifest = {
            "dataset": "Home Credit Default Risk",
            "source": f"https://www.kaggle.com/competitions/{COMPETITION}",
            "bucket": BUCKET,
            "prefix": "raw/",
            "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
            "files": [],
        }

        for filename, path in sorted(files.items()):
            size = path.stat().st_size
            checksum = sha256_file(path)
            key = f"raw/{filename}"
            print(f"Uploading {filename}: {size:,} bytes")
            s3.upload_file(
                str(path),
                BUCKET,
                key,
                ExtraArgs={
                    "ContentType": "text/csv",
                    "Metadata": {"sha256": checksum},
                },
                Config=transfer_config,
            )
            manifest["files"].append(
                {
                    "key": key,
                    "size_bytes": size,
                    "sha256": checksum,
                }
            )
            print(f"Uploaded s3://{BUCKET}/{key} (sha256={checksum})")

        manifest_path = workdir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        s3.upload_file(
            str(manifest_path),
            BUCKET,
            "metadata/ingestion_manifest.json",
            ExtraArgs={"ContentType": "application/json"},
        )

        total_bytes = sum(item["size_bytes"] for item in manifest["files"])
        print(
            f"SUCCESS: uploaded {len(files)} CSV files "
            f"({total_bytes:,} bytes total) to s3://{BUCKET}/raw/"
        )
        print(f"Manifest: s3://{BUCKET}/metadata/ingestion_manifest.json")


if __name__ == "__main__":
    main()
