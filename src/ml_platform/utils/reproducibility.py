"""Reproducibility utilities: seeds, dataset fingerprinting, Git & environment metadata."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost


@dataclass(frozen=True)
class GitMetadata:
    """Git repository state captured for training provenance."""

    is_git_repo: bool
    commit_sha: str | None
    is_dirty: bool | None

    def to_dict(self) -> dict[str, bool | str | None]:
        return asdict(self)


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and environment hashing."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def compute_file_sha256(path: Path) -> str:
    """Compute the deterministic SHA-256 hex digest of a file on disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint from canonical DataFrame contents."""
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def _run_git_command(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def get_git_metadata(repo_root: Path | None = None) -> GitMetadata:
    """Capture Git commit SHA and dirty state if running inside a Git repository."""
    cwd = repo_root or Path.cwd()
    inside = _run_git_command(["rev-parse", "--is-inside-work-tree"], cwd)
    if inside is None or inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        return GitMetadata(is_git_repo=False, commit_sha=None, is_dirty=None)

    sha_proc = _run_git_command(["rev-parse", "HEAD"], cwd)
    commit_sha = sha_proc.stdout.strip() if sha_proc and sha_proc.returncode == 0 else None

    status_proc = _run_git_command(["status", "--porcelain"], cwd)
    is_dirty = (
        bool(status_proc.stdout.strip()) if status_proc and status_proc.returncode == 0 else None
    )

    return GitMetadata(is_git_repo=True, commit_sha=commit_sha, is_dirty=is_dirty)


def get_environment_metadata() -> dict[str, str]:
    """Return runtime Python, OS, and core ML/MLOps library versions."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "mlflow_version": mlflow.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
    }
