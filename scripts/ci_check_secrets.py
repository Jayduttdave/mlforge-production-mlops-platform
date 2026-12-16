"""Lightweight repository secret and Docker build-context hygiene check for CI."""

from __future__ import annotations

import logging
import re
from pathlib import Path

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS Access Key ID", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Private Key Header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("GitHub Token", re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}")),
)

SCAN_DIRS = ("src", "scripts", "tests", "configs", "monitoring", ".github", "infra")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml_platform.ci_secrets")


def verify_repo_hygiene(repo_root: Path = Path(".")) -> list[str]:
    """Verify no .env secrets exist in repo and .dockerignore excludes sensitive artifacts."""
    violations: list[str] = []

    for env_candidate in repo_root.glob(".env*"):
        if env_candidate.name != ".env.example":
            violations.append(f"Forbidden env file present in workspace: {env_candidate.name}")

    dockerignore = repo_root / ".dockerignore"
    if not dockerignore.is_file():
        violations.append("Missing .dockerignore file.")
    else:
        ignore_text = dockerignore.read_text(encoding="utf-8")
        for required_entry in (".env", "mlflow.db", "data/raw"):
            if required_entry not in ignore_text:
                violations.append(
                    f".dockerignore is missing required exclusion '{required_entry}'."
                )

    for subdir in SCAN_DIRS:
        base = repo_root / subdir
        if not base.exists():
            continue
        for file_path in base.rglob("*"):
            if not file_path.is_file() or file_path.suffix in {".pyc", ".joblib", ".png"}:
                continue
            if file_path.name == "ci_check_secrets.py":
                continue
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(content):
                    violations.append(f"Potential {label} detected in {file_path}")

    return violations


def main() -> None:
    violations = verify_repo_hygiene()
    if violations:
        for item in violations:
            logger.error(item)
        raise SystemExit(1)
    logger.info("Repository secret & Docker build-context hygiene check PASSED.")


if __name__ == "__main__":
    main()
