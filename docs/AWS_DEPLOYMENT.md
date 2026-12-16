# AWS Cloud Deployment Guide (`docs/AWS_DEPLOYMENT.md`)

This document specifies the Phase 6 **AWS Cloud Deployment** architecture for **MLForge**, provisioning a cost-conscious single-EC2 production environment with **Terraform**, **Amazon ECR**, **Amazon S3**, **IAM + GitHub OIDC**, **AWS SSM**, and **Amazon CloudWatch**.

---

## 1. Architecture

```text
GitHub Push (main)
       │
       ▼
  Phase 5 CI Passes
       │
       ▼ (OIDC Federation, zero static AWS keys)
  GitHub Actions (.github/workflows/deploy.yml)
       │
       ├── Build & Push Immutable Image ──▶ Amazon ECR (mlforge-api:<GITHUB_SHA>)
       ├── Sync Verified Dataset ─────────▶ Amazon S3 (s3://<bucket>/datasets/raw/)
       └── AWS SSM Run Command ───────────▶ Amazon EC2 (Amazon Linux 2023 + Docker)
                                               ├── Internal MLflow Server (127.0.0.1:5000 -> S3 artifacts)
                                               ├── FastAPI Container (non-root appuser, port 8000)
                                               └── CloudWatch Logs (/aws/ec2/mlforge-prod-*)
```

---

## 2. AWS Services

| Service | Purpose | Intentionally Omitted |
| :--- | :--- | :--- |
| **Amazon ECR** | Private immutable Docker image registry (`mlforge-api`) | — |
| **Amazon S3** | Private durable storage for raw datasets (`datasets/`) and MLflow artifacts (`mlflow-artifacts/`) | — |
| **Amazon EC2** | Single Amazon Linux 2023 instance (`t3.small` configurable) running Docker | EKS, ECS, Lambda, SageMaker |
| **AWS IAM & OIDC** | Least-privilege EC2 instance profile + keyless GitHub OIDC deployment role | Static IAM user keys |
| **AWS SSM** | Keyless deployment execution (`AWS-RunShellScript`) without public SSH | Public SSH (`22/tcp`) |
| **Amazon CloudWatch** | Container stdout logs (`awslogs`) and `cloud-init-output` log retention (`14` days) | Prometheus, Grafana, drift (Phase 7) |

*(ALB, NAT Gateway, RDS, API Gateway, and EKS are intentionally excluded in Phase 6 to keep idle cloud costs minimal.)*

---

## 3. Terraform Structure (`infra/terraform/`)

| File | Responsibility |
| :--- | :--- |
| `provider.tf` | Terraform `>= 1.6`, `aws ~> 5.0`, `random ~> 3.6`, default tags, local state |
| `variables.tf` | Configurable `aws_region`, `instance_type`, `root_volume_size`, `github_repository`, `github_branch`, `s3_bucket_name`, etc. |
| `ecr.tf` | Immutable ECR repository (`scan_on_push = true`, `AES256`, keep last 10 images) |
| `s3.tf` | Globally unique private S3 bucket (Block Public Access, `AES256`, versioning, 30-day noncurrent expiration) |
| `iam.tf` | EC2 instance profile (`mlforge-*-ec2-role`) and GitHub OIDC role (`mlforge-*-github-deploy-role`) |
| `ec2.tf` | Latest AL2023 AMI lookup, CloudWatch log groups, minimal Security Group, IMDSv2 + encrypted `gp3` EC2 instance |
| `user_data.sh.tftpl` | EC2 bootstrap installing Docker, AWS CLI, CloudWatch Agent, and internal MLflow server (`S3` artifact root) |
| `outputs.tf` | Exposes `ecr_repository_url`, `s3_bucket_name`, `ec2_instance_id`, `ec2_public_ip`, `ec2_api_url`, `deployment_role_arn`, etc. |
| `terraform.tfvars.example` | Variable template (`*.tfvars` and `*.tfstate*` are gitignored) |

**Terraform State Note:** Phase 6 uses local Terraform state (`terraform.tfstate` gitignored) because no pre-existing remote state bucket is assumed.

---

## 4. IAM & GitHub OIDC

- **Zero Long-Lived Keys:** Neither GitHub Secrets nor EC2 store `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`.
- **GitHub OIDC Trust Policy (`iam.tf`):** Restricts `sts:AssumeRoleWithWebIdentity` strictly to `aud = "sts.amazonaws.com"` and `sub = "repo:<owner>/<repo>:ref:refs/heads/<branch>"`.
- **EC2 Instance Role:** Attached `AmazonSSMManagedInstanceCore` plus narrowly scoped policies for ECR image pulls, `s3:GetObject`/`PutObject` on `datasets/*` and `mlflow-artifacts/*`, and CloudWatch `logs:PutLogEvents` on `/aws/ec2/mlforge-*`. No `AdministratorAccess` or `AmazonS3FullAccess`.

---

## 5. ECR Configuration

- Repository name: `${project_name}-api` (default `mlforge-api`).
- `image_tag_mutability = "IMMUTABLE"` enforces deployment by Git commit SHA (`${GITHUB_SHA}`).
- `scan_on_push = true` and `AES256` encryption enabled.
- Lifecycle policy expires untagged layers after `7` days and keeps only the latest `10` images.

---

## 6. S3 Configuration

- Bucket naming defaults to `${project_name}-${environment}-artifacts-<random_hex>` for global uniqueness.
- All 4 Block Public Access flags enabled; `AES256` encryption and Versioning enabled.
- Lifecycle rule expires noncurrent versions after `30` days and aborts incomplete multipart uploads after `7` days.
- Prefix layout: `datasets/raw/` and `mlflow-artifacts/`.

---

## 7. EC2 & User-Data

- Resolves the latest official Amazon Linux 2023 x86_64 AMI dynamically via `data "aws_ami" "al2023"`.
- Configurable `instance_type` (default `t3.small`) and encrypted `gp3` `root_volume_size` (`20` GiB).
- Enforces **IMDSv2** (`http_tokens = "required"`).
- `user_data.sh.tftpl` installs Docker + AWS CLI + CloudWatch Agent, verifies `docker --version`, creates `/opt/mlforge/cloud.env`, and starts an internal-only `mlflow-mlflow` container (`127.0.0.1:5000` + Docker network `mlforge-cloud`) configured with `--serve-artifacts --artifacts-destination s3://<bucket>/mlflow-artifacts/`.

---

## 8. AWS SSM Deployment (`scripts/deploy_ec2.sh`)

GitHub Actions triggers `aws ssm send-command` (`AWS-RunShellScript`) on the EC2 instance without opening SSH:
1. Logs into ECR using the EC2 IAM instance profile.
2. Pulls the immutable `${ECR_REPOSITORY_URL}:${IMAGE_TAG}` image.
3. Syncs the verified dataset from S3 and runs `scripts/init_mlflow_registry.py` idempotently so `MLForge-Churn-Model@approved` exists with artifacts stored in S3.
4. Stops/removes the old `mlforge-api` container and starts the new non-root container (`--restart unless-stopped`, `--log-driver awslogs`, `-p 8000:8000`).
5. Polls local `/health` and `/ready`; automatically rolls back to `PREV_IMAGE` if verification fails.

---

## 9. Security Groups

- Inbound: ONLY `api_port` (`8000/tcp`, configurable via `allowed_api_cidr`).
- Closed to public internet: SSH (`22`), MLflow (`5000`), and PostgreSQL (`5432`).
- Outbound: `443/tcp` (ECR/S3/SSM/CloudWatch) and `80/tcp` (AL2023 package mirrors).

---

## 10. CloudWatch

- Docker `awslogs` driver streams `mlforge-api` and `mlforge-mlflow` stdout directly to `/aws/ec2/<project>-<env>-api` and `/aws/ec2/<project>-<env>-mlflow`.
- CloudWatch Agent ships `/var/log/cloud-init-output.log`.
- Log retention capped at `14` days (`var.log_retention_days`) to bound storage costs.

---

## 11. Deployment Workflow (`.github/workflows/deploy.yml`)

1. Triggers automatically via `workflow_run` **only** when Phase 5 `CI` succeeds on `main` (never on PRs), or via `workflow_dispatch` (with optional `rollback_sha`).
2. Assumes `secrets.AWS_DEPLOY_ROLE_ARN` via `aws-actions/configure-aws-credentials@v6` (`id-token: write`).
3. Builds and pushes `mlforge-api:${TARGET_SHA}` to ECR (skipped during `rollback_sha` dispatch).
4. Syncs verified dataset to S3 via `scripts/aws_init_cloud.py`.
5. Deploys via AWS SSM (`scripts/deploy_ec2.sh`) and verifies `Status == "Success"`.
6. Runs `scripts/ci_smoke_test.py --base-url "${EC2_API_URL}"` externally from the runner.

---

## 12. GitHub Repository Variables & Secrets Required

| Name | Type | Example / Source |
| :--- | :--- | :--- |
| `AWS_DEPLOY_ROLE_ARN` | GitHub Secret | Terraform output `deployment_role_arn` |
| `AWS_REGION` | GitHub Variable | `us-east-1` |
| `ECR_REPOSITORY` | GitHub Variable | `mlforge-api` |
| `MLFORGE_S3_BUCKET` | GitHub Variable | Terraform output `s3_bucket_name` |
| `EC2_INSTANCE_ID` | GitHub Variable | Terraform output `ec2_instance_id` |
| `EC2_API_URL` | GitHub Variable | Terraform output `ec2_api_url` |

---

## 13. Model & Artifact Initialization

To initialize cloud data manually from a workstation with AWS credentials:
```bash
python scripts/download_data.py --expected-sha256 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
python scripts/aws_init_cloud.py --bucket <s3_bucket_name> --region us-east-1
```
During SSM deployment, `scripts/deploy_ec2.sh` copies the verified CSV from S3 and executes `scripts/init_mlflow_registry.py` idempotently so `MLForge-Churn-Model@approved` is registered with artifacts in `s3://<bucket>/mlflow-artifacts/`.

---

## 14. Post-Deploy Smoke Tests

Reuses Phase 5's `scripts/ci_smoke_test.py --base-url http://<EC2_PUBLIC_IP>:8000` to verify `/health`, `/ready`, `/api/v1/model/info`, `/api/v1/predict`, and `422` schema-rejection checks (`customerID` and missing fields).

---

## 15. Rollback Procedure

1. **Automated Failure Rollback:** `scripts/deploy_ec2.sh` saves `/opt/mlforge/current_image.txt` before swapping containers and immediately restarts `PREV_IMAGE` if `/health` or `/ready` fails.
2. **Manual / GitHub Dispatch Rollback:** Trigger `Deploy to AWS` (`workflow_dispatch`) with `rollback_sha=<previous_known_good_git_sha>` to re-pull that immutable ECR tag and restart the container.

---

## 16. Cost Considerations

- **EC2 (`t3.small`):** ~$0.0208/hr (~$15/month if left running 24/7; stop or destroy when idle).
- **EBS (`20 GiB gp3`):** ~$1.60/month.
- **S3 + ECR:** Pennies/month (capped to 10 ECR images and 30-day noncurrent S3 expiration).
- **CloudWatch Logs:** 14-day retention stays within or near Free Tier limits for low traffic.

---

## 17. Provisioning & Cleanup

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars   # set github_repository
terraform init
terraform fmt -check
terraform validate
terraform plan
terraform apply

# Destroy all resources when finished to prevent ongoing AWS charges:
terraform destroy
```

---

## 18. Phase 6 Limitations (Honest Scope)

1. **Direct EC2 HTTP (No TLS/ALB):** Exposes `http://<EC2_IP>:8000` directly; not suitable as public production HTTPS without adding TLS/reverse-proxy/ALB hardening later.
2. **Single-EC2 MLflow Metadata:** Durable model artifacts and datasets live in **S3**, while MLflow's SQLite tracking/registry DB (`mlflow.db`) lives on the EC2 EBS volume (no managed RDS in Phase 6) and is therefore **not** multi-AZ or highly available.
3. **No Advanced Observability Yet:** Prometheus, Grafana, latency dashboards, and drift detection belong to Phase 7.
