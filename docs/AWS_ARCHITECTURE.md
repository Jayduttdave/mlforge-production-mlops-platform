# AWS Cloud Architecture

This document defines the AWS infrastructure for **MLForge**, designed around **meaningful, cost-conscious cloud services** that a single engineer can deploy, secure, audit, and operate without unnecessary enterprise overhead.

---

## 1. AWS Architecture Diagram

```mermaid
flowchart TB
    subgraph GitHub["GitHub & CI/CD"]
        GHA["GitHub Actions Runner"]
    end

    subgraph AWS["AWS Account (Single Region, e.g. us-east-1)"]
        IAM_OIDC["IAM Role (GitHub OIDC Federation)"]
        ECR["Amazon ECR (Private Container Registry)"]
        S3[("Amazon S3 (Datasets, MLflow Artifacts, Drift Baselines)")]
        CW["Amazon CloudWatch (Logs, Metrics & Alarms)"]

        subgraph VPC["Default / Hardened VPC"]
            SG["Security Group (Allow 443/80, Restricted Admin)"]
            subgraph EC2["Amazon EC2 Instance (Docker Host + IAM Instance Profile)"]
                Proxy["Reverse Proxy (Nginx / Caddy - TLS & Rate Limit)"]
                API["FastAPI Model Server Container"]
                Proxy --> API
            end
            SG --> EC2
        end
    end

    GHA -->|"1. Assume Role via OIDC"| IAM_OIDC
    GHA -->|"2. Push Image (git_sha)"| ECR
    GHA -->|"3. Trigger Deploy (SSM / SSH)"| EC2
    EC2 -->|"4. Pull Container Image"| ECR
    API -->|"5. Load Approved Model Artifact"| S3
    EC2 -->|"6. Ship Container Logs & Host Metrics"| CW
```

---

## 2. Core AWS Services & Responsibilities

Only five core AWS services are used—each with a clear, non-redundant purpose:

### 2.1 Amazon S3 (Durable Data & Artifact Store)
- **Bucket Layout (Single Bucket with Logical Prefixes or Separate Dev/Prod Prefixes):**
  - `s3://<mlforge-bucket>/datasets/raw/` — Immutable versioned raw churn datasets.
  - `s3://<mlforge-bucket>/datasets/processed/` — Validated split snapshots (if materialized).
  - `s3://<mlforge-bucket>/mlflow-artifacts/` — MLflow run artifacts, fitted `sklearn`+`XGBoost` pipelines, plots, and YAML configs.
  - `s3://<mlforge-bucket>/monitoring/reference/` — Training baseline statistics for drift comparison.
  - `s3://<mlforge-bucket>/monitoring/inference-logs/` — Anonymized batched prediction snapshots for drift evaluation.
- **Controls:** S3 Versioning enabled, Block Public Access enforced (`all 4 flags = true`), server-side encryption (`SSE-S3`), lifecycle rules to expire stale temporary logs.

### 2.2 Amazon ECR (Private Docker Image Registry)
- Stores immutable production API images tagged by `git_sha` (plus optional environment tags).
- **Controls:** Image scanning on push enabled; ECR lifecycle policy retaining the latest `10` images and expiring untagged layers after `7` days to control storage costs.

### 2.3 Amazon EC2 (Production Compute Runtime)
- Runs the containerized FastAPI model server on a right-sized Linux instance (`t3.small` or `t3.medium`, `2 vCPU / 2–4 GB RAM` — Free-Tier `t3.micro`/`t2.micro` compatible for lightweight smoke deployments if XGBoost memory stays bounded).
- Hosts Docker Engine, a lightweight reverse proxy (Nginx or Caddy) for TLS termination and request size/rate limits, and the CloudWatch Logs agent / Docker `awslogs` driver.
- **Note on MLflow & PostgreSQL in Cloud:** For a cost-conscious single-developer deployment, MLflow Tracking + PostgreSQL can run either during training locally/via Docker Compose pointing at S3 for artifacts, or on a lightweight private management setup. Production EC2 serving **only needs S3 read access** to load the pinned model artifact—keeping serving compute stateless and independent of the tracking database at request time.

### 2.4 AWS IAM (Least-Privilege Identity & Access)
Zero static AWS access keys are stored in code, `.env`, or EC2 disk.

| Principal | Permissions Granted (Least Privilege) | Explicitly Denied / Omitted |
| :--- | :--- | :--- |
| **EC2 Instance Profile (`mlforge-ec2-role`)** | `ecr:GetAuthorizationToken`, `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer` on the project ECR repo; `s3:GetObject`, `s3:ListBucket` on model/monitoring prefixes (and `s3:PutObject` strictly on `monitoring/inference-logs/`); `logs:CreateLogStream`, `logs:PutLogEvents` to `/mlforge/api` log group; `ssm:*` minimal session/command permissions if using SSM | No `s3:DeleteBucket`, no `iam:*`, no `ec2:*` admin rights, no write access to raw datasets or MLflow artifacts |
| **GitHub Actions OIDC Role (`mlforge-cicd-role`)** | Trust policy restricted strictly to `repo:<owner>/<repo>:ref:refs/heads/main`; `ecr:PutImage` + upload permissions on project ECR repo; `ssm:SendCommand` scoped by instance tag `Project=mlforge` | No wildcard `*` admin policies; cannot assume role from forks or feature branches |

### 2.5 Amazon CloudWatch (Operational Visibility)
- **Logs:** Docker `awslogs` driver streams structured JSON stdout from FastAPI into `/aws/ec2/mlforge-api` with a `14–30 day` retention policy (preventing unbounded log storage cost).
- **Metrics & Alarms:**
  - EC2 CPU utilization, memory/disk usage (via CloudWatch Agent), and status check alarms.
  - Metric filters on JSON logs for `5xx` error bursts or `/ready` failures, triggering SNS email alerts.

---

## 3. Network & Security Architecture

- **Security Group Rules (EC2):**
  - Inbound `443/tcp` (HTTPS) from `0.0.0.0/0` (or restricted demo CIDR if private).
  - Inbound `80/tcp` redirected to `443` (if using ACME/Let's Encrypt TLS).
  - Inbound `22/tcp` **disabled** when using **AWS Systems Manager (SSM) Session Manager**, or strictly restricted to the operator's `/32` IP.
  - Application port `8000` bound to `127.0.0.1` inside EC2 (never exposed directly to the internet; traffic enters only via the reverse proxy).
- **Outbound Rules:** Restricted to HTTPS (`443/tcp`) for ECR pulls, S3 reads, CloudWatch log shipping, and OS security updates.

---

## 4. Cost-Conscious Design

A key goal of Phase 0 is avoiding enterprise cloud bills for a portfolio/small-production workload:

| Resource | Sizing / Policy | Estimated Cost Strategy |
| :--- | :--- | :--- |
| **EC2** | `t3.small` (or `t3.micro` for Free Tier) | Single instance; can be stopped when idle during demo periods |
| **S3** | Standard tier + lifecycle expiration | Pennies/month for tabular CSVs and <100 MB XGBoost artifacts |
| **ECR** | Lifecycle policy keeping last 10 images | Minimal GB-month storage (~$0.10/GB) |
| **CloudWatch** | 14-day log retention, essential alarms only | Stays within or near AWS Free Tier ingestion/metric limits |
| **NAT Gateway / ALB / EKS** | **Omitted intentionally** | Avoids ~$32–$73+/month fixed idle fees from NAT Gateways, ALBs, and EKS control planes |

---

## 5. Deployment & Rollback Flow on EC2

1. CI pushes image `mlforge-api:<git_sha>` to ECR.
2. CD triggers deployment on EC2 (via SSM Run Command) passing the immutable image tag and pinned `MODEL_VERSION` / `MLFLOW_MODEL_ALIAS`.
3. EC2 pulls the new image from ECR, starts the container with `--restart unless-stopped` and non-root execution, and binds to localhost behind the reverse proxy.
4. CD runs smoke tests against `/health`, `/ready`, and `/api/v1/predict`.
5. **Automated/Fast Rollback:** If smoke tests fail, the deploy script immediately re-runs the previous `<prev_git_sha>` container tag already cached locally or in ECR and verifies `/ready` returns `200`.

---

## 6. Future Scalability Path (Out of Scope for Core Implementation)

Kubernetes (EKS) and ECS are intentionally **excluded** from Phases 1–8 because a single FastAPI container easily serves tens of requests per second on one EC2 instance. If traffic or availability SLAs grow beyond a single host:
1. **Step 1 (Vertical & Multi-AZ):** Front two EC2 instances or an **ECS Fargate** service with an Application Load Balancer (ALB) for zero-downtime blue/green deployments.
2. **Step 2 (Kubernetes / EKS):** Only warranted when operating multiple independent ML/feature microservices, GPU node-pool autoscaling, or multi-team platform multi-tenancy.
