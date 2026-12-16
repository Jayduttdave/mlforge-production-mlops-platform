"""Unit tests validating GitHub Actions CI workflow structure and CI hygiene scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import yaml


def _load_script(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ci_workflow_structure_permissions_and_jobs() -> None:
    workflow_path = Path(".github/workflows/ci.yml")
    raw_text = workflow_path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(raw_text)

    # PyYAML parses bare `on:` as boolean True
    triggers = workflow.get("on", workflow.get(True))
    assert "pull_request" in triggers
    assert "push" in triggers
    assert workflow["permissions"] == {"contents": "read"}

    jobs = workflow["jobs"]
    assert set(jobs.keys()) == {"quality", "tests", "docker", "security", "integration"}
    assert jobs["tests"]["needs"] == ["quality"]
    assert jobs["docker"]["needs"] == ["quality"]
    assert jobs["security"]["needs"] == ["quality"]
    assert jobs["integration"]["needs"] == ["tests", "docker", "security"]

    # Ensure immutable SHA image tagging, no AWS/ECR push in Phase 5, and no docker.sock mount
    assert "mlforge-api:${{ github.sha }}" in raw_text
    assert "trivy-action" in raw_text
    assert "docker.sock" not in raw_text
    assert "amazon-ecr" not in raw_text.lower()
    assert "push: true" not in raw_text.lower()


def test_dependabot_config_is_valid() -> None:
    cfg = yaml.safe_load(Path(".github/dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {item["package-ecosystem"] for item in cfg["updates"]}
    assert ecosystems == {"pip", "docker", "github-actions"}


def test_secret_hygiene_passes_on_repo_and_flags_env_file(tmp_path: Path) -> None:
    secrets_mod = _load_script("ci_check_secrets", "scripts/ci_check_secrets.py")
    assert secrets_mod.verify_repo_hygiene(Path(".")) == []

    (tmp_path / ".dockerignore").write_text(".env\nmlflow.db\ndata/raw\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")
    violations = secrets_mod.verify_repo_hygiene(tmp_path)
    assert any(".env" in v for v in violations)
