# Phase 6 Completion Report — AWS Cloud Deployment

**Project:** MLForge — Production ML + MLOps + Cloud Platform  
**Use Case:** Customer Churn / Retention Prediction  
**Phase:** Phase 6 — AWS Cloud Deployment  

---

## 1. Status

**Phase 6 — IMPLEMENTATION COMPLETE / LIVE AWS DEPLOYMENT PENDING CREDENTIALS & TOOLING**

- All Terraform IaC (`infra/terraform/`), EC2 bootstrap/deploy scripts (`user_data.sh.tftpl`, `scripts/deploy_ec2.sh`, `scripts/aws_init_cloud.py`), GitHub OIDC deployment workflow (`.github/workflows/deploy.yml`), unit tests (`tests/unit/test_aws_infra_and_deploy.py`), and documentation (`docs/AWS_DEPLOYMENT.md`, `README.md`) are implemented and validated locally via Python/YAML/security checks.
- Live `terraform fmt -check`, `terraform validate`, `terraform apply`, OIDC authentication, ECR image push, SSM deployment, CloudWatch log ingestion, and deployed EC2 smoke testing were **not executed** because neither `terraform`, `aws` CLI, nor an AWS account/credentials are configured on this workstation.

---

## 2. AWS Architecture

```text
                    GitHub
                      │
                      │ OIDC (id-token: write)
                      ▼
              GitHub Actions (.github/workflows/deploy.yml)
                      │
                Docker Build & Push (mlforge-api:<GITHUB_SHA>)
                      ▼
                 Amazon ECR (Immutable Tags)
                      │
                      │ pull (via AWS SSM Run Command)
                      ▼
              ┌─────────────────────────────────┐
              │  Amazon EC2 (AL2023 + Docker)   │
              │  ├── MLForge API (:8000, non-root)
              │  └── Internal MLflow (127.0.0.1:5000)
              └───────┬─────────────┬───────────┘
                      │             │
          ┌───────────┘             └────────────┐
          ▼                                      ▼
      Amazon S3                         Amazon CloudWatch
  (datasets & mlflow-artifacts)     (/aws/ec2/mlforge-*-api & -mlflow)
```

---

## 3. Infrastructure

| Component | Terraform File | Configuration Highlights |
| :--- | :--- | :--- |
| **ECR** | [infra/terraform/ecr.tf](infra/terraform/ecr.tf) | `mlforge-api` repository, `IMMUTABLE` tags, `scan_on_push = true`, `AES256`, keeps last `10` images |
| **S3** | [infra/terraform/s3.tf](infra/terraform/s3.tf) | Private globally unique bucket (`${project}-${env}-artifacts-<hex>`), all 4 Block Public Access flags `true`, `AES256`, Versioning `Enabled`, 30-day noncurrent expiry |
| **EC2** | [infra/terraform/ec2.tf](infra/terraform/ec2.tf) | Latest AL2023 x86_64 AMI, configurable `t3.small`, encrypted `20 GiB gp3` EBS, IMDSv2 required (`http_tokens = "required"`), `user_data.sh.tftpl` |
| **IAM** | [infra/terraform/iam.tf](infra/terraform/iam.tf) | Least-privilege EC2 instance role (`AmazonSSMManagedInstanceCore` + scoped ECR/S3/CloudWatch) and branch-restricted GitHub OIDC role |
| **SSM** | [infra/terraform/iam.tf](infra/terraform/iam.tf) & [scripts/deploy_ec2.sh](scripts/deploy_ec2.sh) | Keyless deployment via `AWS-RunShellScript` without public SSH |
| **CloudWatch** | [infra/terraform/ec2.tf](infra/terraform/ec2.tf) & [infra/terraform/user_data.sh.tftpl](infra/terraform/user_data.sh.tftpl) | Log groups `/aws/ec2/<project>-<env>-api` and `-mlflow` (`14`-day retention), Docker `awslogs` driver, CloudWatch Agent for `cloud-init-output.log` |
| **Security Group** | [infra/terraform/ec2.tf](infra/terraform/ec2.tf) | Inbound ONLY `api_port` (`8000/tcp`); SSH (`22`), MLflow (`5000`), and PostgreSQL (`5432`) closed |

---

## 4. Terraform

Files created under [infra/terraform/](infra/terraform/):
- `provider.tf`, `variables.tf`, `ecr.tf`, `s3.tf`, `iam.tf`, `ec2.tf`, `user_data.sh.tftpl`, `outputs.tf`, `terraform.tfvars.example`
- `.gitignore` updated for `.terraform/`, `*.tfstate*`, `*.tfvars`, and `*.pem`.
- **Static Check:** Verified all expected files and security baselines via `tests/unit/test_aws_infra_and_deploy.py` (`68/68` pytest passed).
- **Terraform CLI Validation:** **Unverified** (`terraform` binary not installed locally; run `terraform fmt -check && terraform validate` once Terraform is installed).

---

## 5. OIDC

- **Provider:** Conditional `aws_iam_openid_connect_provider.github` for `https://token.actions.githubusercontent.com` (`sts.amazonaws.com`).
- **Trust Policy:** Restricts `sts:AssumeRoleWithWebIdentity` strictly to `aud = "sts.amazonaws.com"` and `sub = "repo:${var.github_repository}:ref:refs/heads/${var.github_branch}"`.
- **Workflow Permissions:** `.github/workflows/deploy.yml` grants only `contents: read` and `id-token: write`.
- **Permissions Scoped:** ECR push to `aws_ecr_repository.api.arn`, `ssm:SendCommand` scoped to `AWS-RunShellScript` and `aws_instance.api.arn`, and `ssm:GetCommandInvocation` / `ListCommandInvocations`.

---

## 6. Deployment

```text
GitHub Push (main) -> Phase 5 CI Passes -> OIDC Role Assume -> Push ECR (mlforge-api:<SHA>)
-> Sync Verified CSV to S3 -> AWS SSM Run Command (scripts/deploy_ec2.sh) -> EC2 Container Restart
-> External Smoke Test (scripts/ci_smoke_test.py --base-url http://<EC2_IP>:8000)
```

---

## 7. Model

- Durable raw datasets (`datasets/raw/`) and MLflow artifacts (`mlflow-artifacts/`) reside in private **S3**.
- EC2 `user_data.sh.tftpl` starts an internal-only `mlflow-mlflow` container (`127.0.0.1:5000` + Docker network `mlforge-cloud`) configured with `--serve-artifacts --artifacts-destination s3://<bucket>/mlflow-artifacts/` and EC2-local SQLite metadata (`/opt/mlforge/mlflow/db/mlflow.db`).
- During SSM deployment, `scripts/deploy_ec2.sh` copies the verified CSV from S3 and executes `scripts/init_mlflow_registry.py` idempotently inside the immutable API image so `MLForge-Churn-Model@approved` is registered (with `@production` not auto-promoted).

---

## 8. Smoke Test

- `deploy.yml` invokes Phase 5's `scripts/ci_smoke_test.py --base-url "${EC2_API_URL}"` directly after SSM deployment.
- **Deployed Endpoint Results:** **Unverified (not executed)** — no AWS EC2 instance provisioned yet.

---

## 9. CloudWatch

- Docker `awslogs` driver ships `mlforge-api` and `mlforge-mlflow` container logs to `/aws/ec2/${project}-${env}-api` and `-mlflow`; CloudWatch Agent collects `/var/log/cloud-init-output.log`.
- **Live CloudWatch Ingestion:** **Unverified (not executed)** — awaiting AWS provisioning.

---

## 10. Security

- Zero static AWS keys in Git, workflows, Dockerfile, or EC2 user-data (`scripts/ci_check_secrets.py` scans `src`, `scripts`, `tests`, `configs`, `.github`, and `infra` with `0` violations).
- IAM least privilege (no `AdministratorAccess`, no `AmazonS3FullAccess`).
- S3 completely private (`block_public_acls`, `block_public_policy`, `ignore_public_acls`, `restrict_public_buckets = true`).
- PostgreSQL (`5432`), MLflow (`5000`), and SSH (`22`) closed in Security Group; EC2 enforces IMDSv2 and encrypted `gp3` EBS.

---

## 11. Rollback

- **Automatic Rollback:** `scripts/deploy_ec2.sh` saves the previous running image tag in `/opt/mlforge/current_image.txt` and restores `PREV_IMAGE` automatically if the new image fails local `/health` or `/ready`.
- **Manual Rollback:** Re-run `.github/workflows/deploy.yml` (`workflow_dispatch`) with `rollback_sha=<previous_git_sha>` to deploy the prior immutable ECR tag without rebuilding.
- **Live Rollback Execution:** **Unverified** — awaiting live EC2 deployment.

---

## 12. Cost

- Modest portfolio footprint: `t3.small` EC2 (~$0.0208/hr), `20 GiB gp3` EBS (~$1.60/month), S3 + ECR (~pennies/month with 10-image ECR cap and 30-day S3 noncurrent expiry), CloudWatch 14-day retention.
- Intentionally avoids ALB, NAT Gateway, RDS, ECS, and EKS idle charges.
- `terraform destroy` documented in [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md).

---

## 13. Known Limitations

- **Direct EC2 HTTP (No TLS/ALB):** Exposes `http://<EC2_IP>:8000`; HTTPS termination is deferred to hardening/load-balancing enhancements.
- **EC2-Local MLflow Metadata DB:** While artifacts/datasets are durable in S3, MLflow's SQLite registry metadata resides on EC2 EBS (not multi-AZ RDS).
- **Local Tooling & AWS Account Unavailable:** `terraform` CLI, `aws` CLI, and live AWS credentials were not available locally, so live provisioning and deployed verification are pending.

---

## 14. Phase Boundary

Confirmed **Phase 7–9 functionality was NOT implemented**:
- No Prometheus metrics endpoint or server
- No Grafana dashboards
- No data drift or model drift detection
- No custom latency/ML monitoring alerts or automated retraining

---

## 15. Phase 7 Handoff

Phase 7 (**Monitoring & Model Observability**) will consume Phase 6 directly:
1. Instrument the FastAPI service (`src/ml_platform/serving/`) with structured request logging (`request_id`, `model_version`, `latency_ms`) and Prometheus `/metrics` telemetry.
2. Add ML monitoring (prediction distribution, feature distribution, and data/prediction drift checks against training reference baselines).
3. Wire Grafana/CloudWatch operational visibility on top of the Phase 4 Docker and Phase 6 AWS infrastructure.
