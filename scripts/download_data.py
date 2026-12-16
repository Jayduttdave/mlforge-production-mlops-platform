"""Reproducible acquisition script for the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import argparse
import hashlib
import logging
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEFAULT_OUTPUT_PATH = Path("data/raw/telco_customer_churn.csv")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml_platform.download_data")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    url: str = DATASET_URL,
    force: bool = False,
    expected_sha256: str | None = None,
) -> Path:
    """Download the IBM Telco Customer Churn dataset deterministically."""
    if output_path.exists() and not force:
        actual_sha = sha256_file(output_path)
        logger.info(
            "Dataset already exists at %s (sha256=%s). Use --force to re-download.",
            output_path,
            actual_sha,
        )
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(
                f"Dataset SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}."
            )
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".csv.tmp")
    logger.info("Downloading Telco Customer Churn dataset from %s", url)

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "MLForge-Phase1-DataFetcher/0.1"},
    )
    with urllib.request.urlopen(request, timeout=30) as response, tmp_path.open("wb") as out_file:
        out_file.write(response.read())

    if tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise ValueError("Downloaded dataset is empty.")

    actual_sha = sha256_file(tmp_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded dataset SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}."
        )

    tmp_path.replace(output_path)
    logger.info(
        "Dataset saved to %s (%d bytes, sha256=%s)",
        output_path,
        output_path.stat().st_size,
        actual_sha,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public Telco Customer Churn CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for raw CSV.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if destination file exists.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest to verify dataset integrity.",
    )
    args = parser.parse_args()
    download_dataset(
        output_path=args.output,
        force=args.force,
        expected_sha256=args.expected_sha256,
    )


if __name__ == "__main__":
    main()
