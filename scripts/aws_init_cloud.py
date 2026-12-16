"""Phase 6 cloud data/artifact initialization helper for Amazon S3."""

from __future__ import annotations

import argparse
import hashlib
import logging
import subprocess
from pathlib import Path

EXPECTED_DATASET_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DEFAULT_LOCAL_DATASET = Path("data/raw/telco_customer_churn.csv")
DEFAULT_S3_KEY = "datasets/raw/telco_customer_churn.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml_platform.aws_init_cloud")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_dataset_to_s3(
    bucket: str,
    region: str,
    local_path: Path = DEFAULT_LOCAL_DATASET,
    s3_key: str = DEFAULT_S3_KEY,
) -> str:
    """Verify dataset SHA-256 locally and upload to private S3 bucket via AWS CLI."""
    if not local_path.is_file():
        raise FileNotFoundError(
            f"Local dataset missing at {local_path}. Run scripts/download_data.py first."
        )

    actual_sha = sha256_file(local_path)
    if actual_sha != EXPECTED_DATASET_SHA256:
        raise ValueError(
            f"Dataset SHA-256 mismatch: expected {EXPECTED_DATASET_SHA256}, got {actual_sha}."
        )

    s3_uri = f"s3://{bucket}/{s3_key}"
    logger.info("Uploading verified dataset (sha256=%s) to %s", actual_sha[:12], s3_uri)
    subprocess.run(
        [
            "aws",
            "s3",
            "cp",
            str(local_path),
            s3_uri,
            "--region",
            region,
            "--metadata",
            f"sha256={actual_sha}",
        ],
        check=True,
    )
    logger.info("Dataset upload complete: %s", s3_uri)
    return s3_uri


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload verified Telco Churn dataset to Phase 6 S3 bucket."
    )
    parser.add_argument("--bucket", required=True, help="Target S3 bucket name.")
    parser.add_argument("--region", default="us-east-1", help="AWS region.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_LOCAL_DATASET,
        help="Path to local CSV dataset.",
    )
    args = parser.parse_args()
    upload_dataset_to_s3(bucket=args.bucket, region=args.region, local_path=args.dataset)


if __name__ == "__main__":
    main()
