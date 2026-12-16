"""Unit tests validating Phase 6 Terraform IaC, deploy workflow, and cloud init script."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import yaml


def _load_script(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_terraform_files_exist_and_follow_security_baseline() -> None:
    tf_dir = Path("infra/terraform")
    expected_files = (
        "provider.tf",
        "variables.tf",
        "ecr.tf",
        "s3.tf",
        "iam.tf",
        "ec2.tf",
        "outputs.tf",
        "user_data.sh.tftpl",
        "terraform.tfvars.example",
    )
    for filename in expected_files:
        assert (tf_dir / filename).is_file(), f"Missing Terraform file: {filename}"

    s3_tf = (tf_dir / "s3.tf").read_text(encoding="utf-8")
    assert "block_public_acls       = true" in s3_tf
    assert "block_public_policy     = true" in s3_tf
    assert "ignore_public_acls      = true" in s3_tf
    assert "restrict_public_buckets = true" in s3_tf
    assert "AES256" in s3_tf

    ecr_tf = (tf_dir / "ecr.tf").read_text(encoding="utf-8")
    assert 'image_tag_mutability = "IMMUTABLE"' in ecr_tf
    assert "scan_on_push = true" in ecr_tf

    iam_tf = (tf_dir / "iam.tf").read_text(encoding="utf-8")
    assert "token.actions.githubusercontent.com" in iam_tf
    assert "sts:AssumeRoleWithWebIdentity" in iam_tf
    assert "AmazonSSMManagedInstanceCore" in iam_tf
    assert "AdministratorAccess" not in iam_tf
    assert "AmazonS3FullAccess" not in iam_tf

    ec2_tf = (tf_dir / "ec2.tf").read_text(encoding="utf-8")
    assert 'http_tokens   = "required"' in ec2_tf
    assert "encrypted             = true" in ec2_tf
    # SSH (22), MLflow (5000), and PostgreSQL (5432) must not be opened in SG
    assert "from_port   = 22" not in ec2_tf
    assert "from_port   = 5000" not in ec2_tf
    assert "from_port   = 5432" not in ec2_tf


def test_deploy_workflow_uses_oidc_ssm_and_ci_gate() -> None:
    raw = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(raw)

    triggers = workflow.get("on", workflow.get(True))
    assert "workflow_run" in triggers
    assert "pull_request" not in triggers
    assert workflow["permissions"] == {"contents": "read", "id-token": "write"}

    assert "aws-actions/configure-aws-credentials@v6" in raw
    assert "aws-actions/amazon-ecr-login@v2" in raw
    assert "aws ssm send-command" in raw
    assert "scripts/ci_smoke_test.py" in raw
    assert "AWS_ACCESS_KEY_ID" not in raw
    assert "AWS_SECRET_ACCESS_KEY" not in raw


def test_aws_init_cloud_verifies_dataset_sha256(tmp_path: Path) -> None:
    mod = _load_script("aws_init_cloud", "scripts/aws_init_cloud.py")
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col1\nval1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.upload_dataset_to_s3(bucket="dummy-bucket", region="us-east-1", local_path=bad_csv)
