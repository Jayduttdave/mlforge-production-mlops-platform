# MLForge — Technical & MLOps Interview Preparation Guide

Interview answers grounded strictly in the implemented **MLForge — Production ML + MLOps + Cloud Platform** codebase and verified metrics.

---

## A. Elevator Pitches

### 30-Second Explanation
> "MLForge is an end-to-end production ML and MLOps platform for customer churn prediction on the IBM Telco dataset (`7,043` rows). Instead of stopping at a notebook, I built a deterministic Python training pipeline wrapped in MLflow Tracking and Model Registry (`@candidate` -> `@approved`), served the exact serialized scikit-learn pipeline through a hardened FastAPI service with request correlation, rate limiting, and API auth, packaged it in multi-stage Docker Compose with Prometheus/Grafana observability and PSI drift detection, and automated CI/CD and Terraform AWS infrastructure using GitHub Actions OIDC."

### 1-Minute Explanation
> "I built MLForge to demonstrate taking tabular churn modeling from raw data to a reproducible, observable, and cloud-deployable system. On the ML side, raw data goes through SHA-256 verification, schema validation, target/ID stripping, stratified splitting (`5,634` dev / `1,409` test), and 5-fold cross-validation comparing Logistic Regression, Random Forest, Gradient Boosting, and XGBoost. Logistic Regression won (`0.6703` CV and Test PR-AUC, `0.7861` Test Recall) because balanced linear weights captured churn better than heavier ensembles. That entire preprocessing + model pipeline is logged to MLflow (`MLForge-Churn`), gated on four automated checks, and served via `@approved` alias through a single-instance hardened FastAPI service (`34.24 ms` local single prediction latency) with `413`/`429`/`401`/`504` protections, bounded SQLite drift storage (`PSI`), Prometheus alerting, GitHub Actions CI, and modular Terraform for ECR, S3, EC2, SSM, and CloudWatch."

### 2-Minute Engineering Story
> "MLForge started from a clean engineering rule: avoid notebook glue, avoid training inside an API, and keep ML pipelines reproducible and cost-conscious.
>
> In Phase 1, I built a modular Python `3.12` package (`src/ml_platform/`) using Pydantic settings and `sklearn.pipeline.Pipeline`. Because the IBM Telco dataset has moderate imbalance (`26.54%` churn) and `11` blank strings in `TotalCharges`, I embedded a stateless `ChurnDataCleaner` and `ColumnTransformer` directly inside every candidate pipeline so imputation, scaling, and encoding fit strictly inside CV folds with zero leakage. Using `PR-AUC` and a `0.50` recall floor, balanced Logistic Regression beat Random Forest, Gradient Boosting, and XGBoost on both CV PR-AUC (`0.6703`) and CV Recall (`0.7953`).
>
> In Phases 2 and 3, I integrated MLflow (`MLForge-Churn`, registry `MLForge-Churn-Model`) with nested candidate runs, a strict 19-feature signature, four validation gates before granting `@approved` (reserving `@production` for explicit promotion), and a decoupled FastAPI `ModelManager` that loads the registry alias once at startup with exact `0.0` prediction parity against direct MLflow scoring.
>
> In Phases 4 through 8, I added a non-root multi-stage Dockerfile, PostgreSQL-backed MLflow Compose stack, a 5-job GitHub Actions pipeline with `pip-audit` and Trivy, modular Terraform for single-EC2 AWS deployment via keyless OIDC and SSM with automatic rollback, Prometheus/Grafana telemetry (`X-Request-ID`, `/metrics`, SQLite ring-buffer PSI drift checks, and 6 alert rules), plus Phase 8 request limits (`413`), sliding-window rate limiting (`429`), optional constant-time API-key auth (`401`), timeouts (`504`), and graceful degradation when SQLite fails. All `89` tests (`92%` coverage), `ruff`, `mypy`, secret scans, and Compose validations pass locally; live Docker daemon startup, GitHub CI execution, and AWS provisioning remain unexecuted locally and are explicitly documented as such."

---

## B. Architecture Questions

1. **Explain MLForge.**
   MLForge is an end-to-end Customer Churn ML platform separating offline reproducible training/governance (validation, 5-fold CV, MLflow Tracking/Registry) from online inference (FastAPI `ModelManager`, security middleware, Prometheus telemetry, and bounded PSI drift checks), packaged with Docker Compose, GitHub Actions, and Terraform AWS infrastructure.

2. **Why is this an MLOps project?**
   Because model accuracy is only one stage. MLForge solves training-serving skew via serialized MLflow `Pipeline` artifacts, enforces automated regression/signature gates before registry approval, verifies code quality/secrets/containers in CI, ships immutable SHA-tagged images cleanly via OIDC + SSM with rollback, monitors drift via PSI, and isolates serving from telemetry storage failures.

3. **Explain the architecture.**
   Offline CLI training validates raw CSVs (`7,043` rows), runs CV, evaluates once on `1,409` test rows, and registers `MLForge-Churn-Model` with `@candidate` and `@approved` aliases. Online FastAPI loads `@approved` once at startup via `ModelManager`, protects ingress with security middleware (correlation -> auth -> rate limit -> byte limit -> timeout), scores via `ChurnPredictionService`, logs non-PII stdout JSON for CloudWatch, emits `/metrics` for Prometheus/Grafana, and records anonymized features into a `5,000`-row SQLite WAL buffer.

4. **Explain the training pipeline.**
   `run_training` loads CSV/Parquet, verifies schema/missingness, strips `customerID` and `Churn`, performs an `80/20` stratified split (`seed=42`), evaluates `4` models via 5-fold `StratifiedKFold`, selects the top CV `PR-AUC` model above `0.50` recall (tie tolerance `0.005` favoring simpler models), refits once on full development data, evaluates once on holdout test data, and writes `.joblib` and JSON reports.

5. **Explain the serving pipeline.**
   `ModelManager.load()` resolves `models:/MLForge-Churn-Model@approved`, validates the 19-feature signature and sanity inference under a `30s` load timeout, and caches the pipeline in memory. `POST /api/v1/predict` and `/predict/batch` validate inputs with Pydantic v2 (`extra="forbid"`), convert to ordered DataFrames, call `ModelManager.predict_proba_batch`, record non-blocking telemetry, and return structured responses.

6. **Explain MLflow's role.**
   MLflow serves two distinct functions: (a) **Tracking** (`MLForge-Churn`) stores nested CV runs, dataset `SHA-256`, environment versions, config YAML, and comparison artifacts; (b) **Model Registry** (`MLForge-Churn-Model`) tracks immutable model versions and mutable aliases (`@candidate`, `@approved`, `@production`).

7. **Explain model registry aliases.**
   Rather than hardcoding fragile version integers in API config, serving resolves `models:/MLForge-Churn-Model@approved` (or `@production`). Every registered model receives `@candidate`, passes 4 validation gates to receive `@approved`, and waits for an explicit deployment decision before receiving `@production`.

8. **Explain the prediction request lifecycle.**
   Request enters `RequestCorrelationMiddleware` (sets/echoes `X-Request-ID`, starts timer) -> `SecurityHardeningMiddleware` (optional constant-time auth `401`, peer rate limit `429`, byte limit `413`, `30s` timeout `504`, security headers) -> Pydantic validation (`422`) -> `ChurnPredictionService` -> `ModelManager` pipeline (`19` features) -> safe monitoring SQLite write -> JSON log + Prometheus counters -> HTTP `200`.

9. **Explain the AWS architecture.**
   Single-EC2 cost-conscious topology provisioned by Terraform: GitHub Actions authenticates via **OIDC** (zero static AWS keys), pushes immutable `mlforge-api:<SHA>` to **ECR**, uploads verified datasets to **S3**, runs **SSM** (`deploy_ec2.sh`) over EC2 (`Amazon Linux 2023`, `t3.small`, inbound port `8000` only, IMDSv2 enforced), stores MLflow artifacts on S3, and ships container logs via Docker `awslogs` to **CloudWatch**.

10. **Explain CI/CD.**
    `ci.yml` runs `quality` (`ci_check_secrets.py`, Ruff lint/format, Mypy, Compose config) -> parallel `tests` (`pytest`, SHA-256 data check, `ci_ml_quality_gate.py`), `docker` (multi-stage build, `whoami == appuser`, `/health`), and `security` (`pip-audit`, Trivy image scan, Trivy config scan) -> `integration` (`docker compose up -d`, `ci_smoke_test.py`, `down -v`). Passing `CI` on `main` triggers `deploy.yml`.

---

## C. ML Questions

1. **Why Logistic Regression?**
   It achieved the **highest CV PR-AUC (`0.6703 ± 0.0209`)** and **highest CV Recall (`0.7953 ± 0.0380`)**, outperforming Random Forest (`0.6632` PR-AUC), Gradient Boosting (`0.6697` PR-AUC, `0.5338` Recall), and XGBoost (`0.6665` PR-AUC, `0.7793` Recall), while offering faster inference and lower complexity (`complexity_rank=1`).

2. **Why PR-AUC?**
   Precision-Recall AUC evaluates ranking quality specifically for the positive minority class (`26.54%` churn) without getting inflated by abundant True Negatives (`73.46%` non-churn), directly matching retention-campaign prioritization.

3. **Why not accuracy?**
   A trivial "nobody churns" classifier achieves `73.46%` accuracy on this dataset while missing `100%` of churners (`0.0` recall). Accuracy hides false negatives under class imbalance.

4. **How did you handle class imbalance?**
   Through `class_weight="balanced"` on Logistic Regression and Random Forest, `scale_pos_weight = 2.768562` computed strictly from development data for XGBoost, a `0.50` recall selection floor, and PR-AUC optimization. *(Notice Logistic Regression's `test_recall = 0.7861` vs unweighted Gradient Boosting's `0.5338` CV Recall proves why class weighting mattered.)*

5. **Why no SMOTE?**
   At `1 : 2.77` moderate imbalance, balanced class weights preserve calibration-like probability ordering and capture `~79%` recall cleanly without generating synthetic boundary points that risk overfitting or distorting probabilities.

6. **How did you prevent data leakage?**
   `Churn` and `customerID` are stripped before splitting; the `20%` test split (`1,409` rows) stays untouched until final single-pass evaluation; and `ChurnDataCleaner` + `SimpleImputer` + `StandardScaler` + `OneHotEncoder` sit inside `sklearn.pipeline.Pipeline` so they fit strictly on training fold rows inside `StratifiedKFold`.

7. **How did you validate the model?**
   With 5-fold `StratifiedKFold` CV for candidate comparison, single holdout evaluation (`Test PR-AUC=0.6703`, `Test Recall=0.7861`, `ROC-AUC=0.8477`, `Precision=0.5113`, `F1=0.6196`, `Accuracy=0.7438`, `TN=754, FP=281, FN=80, TP=294`), plus 4 MLflow gates (`recall >= 0.50`, finite metrics, load/predict sanity, lineage completeness).

8. **How did you ensure reproducibility?**
   Central `seed=42` (`random`, `numpy`, `PYTHONHASHSEED`, CV, estimators), SHA-256 dataset fingerprinting (`16320c9c...`), pinned `uv.lock`, saved `training_config.yaml`, and repeated-run determinism assertions (`ci_ml_quality_gate.py` checks identical `PR-AUC`/`Recall` within `1e-6`).

9. **Why these candidate models?**
   They cover linear (`LogisticRegression`), bagging (`RandomForest`), un-weighted classical boosting (`GradientBoosting`), and regularized histogram boosting (`XGBoost`)—providing an interpretable baseline against diverse tree ensembles.

10. **What would you improve in the model?**
    Add probability calibration (`CalibratedClassifierCV` / Brier score logging) since `class_weight="balanced"` shifts raw probabilities upward (`mean_probability = 0.412` vs base rate `0.265`), tune decision threshold on business retention costs, and engineer domain/interaction features if richer behavioral logs become available.

---

## D. MLOps Questions

1. **Why MLflow?**
   Open-source, portable across local SQLite (dev), Docker PostgreSQL (local production), and S3 artifacts (AWS), with clean Scikit-learn `Pipeline` packaging and alias-based Registry resolution.

2. **How is the model registered?**
   After final test evaluation, `mlflow.sklearn.log_model` logs the full preprocessing+classifier pipeline with inferred signature + `input_example`, registers `MLForge-Churn-Model`, attaches `dataset_sha256`/metrics tags, and assigns `@candidate`.

3. **How is the approved model selected?**
   `evaluate_validation_gates` checks 4 gates: `test_recall >= 0.50`, finite valid metrics, successful MLflow artifact load + prediction on 5 rows, and present lineage metadata (`dataset_sha256`, `seed`, config, env). Passing all 4 promotes `@candidate` to `@approved`.

4. **How would production promotion work?**
   Intentionally decoupled (`promote_to_production=false` by default). An operator or release step verifies `@approved` staging checks and executes `promote_model_alias(..., alias="production")` while serving switches via `MLFORGE_SERVING_MODEL_ALIAS=production`.

5. **How do you rollback?**
   Three layers: (1) Automatic rollback in `scripts/deploy_ec2.sh` restores `PREV_IMAGE` from `/opt/mlforge/current_image.txt` if `/health` or `/ready` fails; (2) Manual `deploy.yml` `workflow_dispatch` with `rollback_sha` redeploys a previous immutable ECR tag; (3) Model alias rollback points `@approved`/`@production` back to the prior version in MLflow.

6. **How do you detect drift?**
   `/api/v1/monitoring/drift` reads the rolling observation window from `BoundedMonitoringStore` (returning `insufficient_data` if `< 30` samples) and runs `evaluate_drift` across all `3` numerical features, `16` categorical features, and predicted probabilities against `artifacts/monitoring/reference_baseline.json`.

7. **What is PSI?**
   **Population Stability Index**: `sum((actual_i - expected_i) * ln(actual_i / expected_i))` across baseline quantile bins (or category proportions) with `1e-6` epsilon smoothing. Configured thresholds: `< 0.10` no drift, `0.10–0.20` moderate drift, `> 0.20` significant drift (`mlforge_drift_status_code = 2`).

8. **What happens when monitoring fails?**
   `BoundedMonitoringStore` catches `sqlite3.Error`/`OSError`, marks `is_degraded=True`, prediction requests still return HTTP `200`, `mlforge_monitoring_write_errors_total` increments, `mlforge_monitoring_store_degraded` switches to `1`, and `/monitoring/summary` + `/drift` report `status = "degraded"`.

9. **What happens when MLflow fails?**
   Startup catches `ModelLoadError` (including `30s` `ThreadPoolExecutor` load timeout) so the container stays alive reporting `/health -> 200`, `/ready -> 503 MODEL_NOT_READY`, and `/predict -> 503` without downloading arbitrary fallbacks.

10. **How would you scale this system?**
    Replace single-EC2 container serving with ECS/Fargate behind an Application Load Balancer + HTTPS, move MLflow metadata and monitoring SQLite persistence to Amazon RDS PostgreSQL, externalize rate limiting to API Gateway/WAF or Redis, and point Prometheus to multi-target service discovery.

---

## E. Production Questions

1. **How is the API secured?**
   `SecurityHardeningMiddleware` enforces `1 MiB` body byte caps (`413`), batch limits (`422`), sliding-window peer rate limits (`429`), optional constant-time API keys (`401`), `30s` request timeouts (`504`), strict Pydantic schemas, security headers, non-PII JSON logging with secret redaction, and non-root read-only containers.

2. **How does rate limiting work?**
   `InMemorySlidingWindowRateLimiter` uses `threading.Lock()` and timestamp `deque`s per TCP peer IP (`scope["client"][0]`) inside an LRU `OrderedDict` (`max_clients=10,000`), exempting `/health` and `/ready` and returning `429` with `Retry-After` and `X-RateLimit-*` headers.

3. **Why is the rate limiter in-process?**
   Because MLForge deploys to a single EC2 instance; adding Redis solely for single-instance rate limiting violates the project's cost-conscious simplicity principle.

4. **How would you scale rate limiting?**
   Move edge throttling to AWS API Gateway / WAF / ALB rules or back the FastAPI limiter with shared Redis/Elasticache state once running multiple API tasks/instances.

5. **How are secrets handled?**
   Zero secrets in Git, `.env.example`, Compose, Docker images, or logs (`repr=False` on `api_key`, `JsonFormatter` redacts Bearer tokens/`AKIA...` keys). `ci_check_secrets.py` gates CI, and AWS production deployment injects secrets at runtime via IAM OIDC, SSM/Secrets Manager, and EC2 environment configuration.

6. **How does the container stay secure?**
   Multi-stage `python:3.12-slim` image excludes dev tools (`--no-dev`), runs as non-root `appuser` (`uid 1001`), blocks `.env`/`data/raw`/`mlflow.db` via `.dockerignore`, drops `ALL` Linux capabilities, disables privilege escalation (`no-new-privileges:true`), uses `read_only: true` + `tmpfs` (`noexec,nosuid`), restricts ports, and runs Trivy image + config scans in CI.

7. **What happens during model-load failure?**
   `ModelManager.load()` catches errors or `30s` timeout, clears `_model`/`_metadata`, logs `startup_model_load_failed` without internal paths/credentials, and leaves `/health -> 200` while `/ready` and `/predict` return `503 MODEL_NOT_READY`.

8. **What happens during prediction failure?**
   `ChurnPredictionService` increments `mlforge_prediction_errors_total`, raises/returns `500 PREDICTION_FAILED` with `request_id` (zero tracebacks), and recovers immediately on subsequent valid requests.

9. **How are timeouts handled?**
   `MLFORGE_REQUEST_TIMEOUT_SECONDS` (`30s`) wraps middleware dispatch with `asyncio.wait_for` (`504 REQUEST_TIMEOUT`); `MLFORGE_MODEL_LOAD_TIMEOUT_SECONDS` (`30s`) wraps MLflow loading via `ThreadPoolExecutor` + `MLFLOW_HTTP_REQUEST_TIMEOUT`; `MLFORGE_MONITORING_TIMEOUT_SECONDS` (`5s`) sets SQLite connection timeout + `PRAGMA busy_timeout`.

10. **How does graceful shutdown work?**
    Container receives `STOPSIGNAL SIGTERM` (`stop_grace_period: 20s`); FastAPI `lifespan` exits `yield` into `finally:`, checkpoints SQLite WAL cleanly (`store.close()`), releases model references (`manager.close()`), and flushes `ml_platform` log handlers.

---

## F. AWS Questions

1. **Why ECR?**
   Private, AES256-encrypted Docker image storage supporting `IMMUTABLE` tags (`mlforge-api:<GITHUB_SHA>`), `scan_on_push = true`, and lifecycle cleanup (`10` images max).

2. **Why EC2?**
   Modest predictable single-instance cost (`t3.small` ~`$0.0208/hr`) sufficient to host Dockerized MLflow + FastAPI without paying EKS/ALB/NAT Gateway overhead.

3. **Why S3?**
   Durable, private, AES256-encrypted, versioned object storage separating raw datasets and MLflow artifacts from ephemeral EC2 compute.

4. **Why OIDC?**
   Eliminates static long-lived `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` secrets in GitHub Actions by exchanging short-lived signed GitHub OIDC tokens bound to the exact repo and `main` branch.

5. **How does GitHub authenticate to AWS?**
   `deploy.yml` requests `id-token: write`, exchanges its OIDC JWT with `sts.amazonaws.com` via `aws_iam_openid_connect_provider`, and assumes `mlforge-prod-github-deploy-role` whose IAM trust policy validates `aud` and `sub = "repo:<owner>/<repo>:ref:refs/heads/<branch>"`.

6. **How does deployment happen?**
   After `CI` passes on `main`, `deploy.yml` pushes `mlforge-api:<SHA>` to ECR, syncs verified data to S3, runs `aws ssm send-command` (`AWS-RunShellScript`) executing `scripts/deploy_ec2.sh` on EC2, and runs external HTTP smoke tests (`scripts/ci_smoke_test.py`).

7. **How does rollback happen?**
   Automatically inside `scripts/deploy_ec2.sh` (using saved `/opt/mlforge/current_image.txt` on probe failure) or manually via `workflow_dispatch` with `rollback_sha`.

8. **How does CloudWatch fit in?**
   EC2 Docker `awslogs` driver ships structured single-line JSON container stdout directly to `/aws/ec2/<project>-<env>-api` and `-mlflow` log groups (`14`-day retention), while CloudWatch Agent captures `/var/log/cloud-init-output.log`.

9. **How would you migrate to a larger production architecture?**
   Put ECS/Fargate API tasks behind an ALB with ACM TLS, use RDS PostgreSQL for MLflow + monitoring storage, keep S3/ECR/CloudWatch, add multi-AZ targets and autoscaling, and front ingress with AWS WAF + Secrets Manager.

---

## G. Difficult Questions (Candid Engineering Answers)

1. **"Did you actually deploy this to AWS?"**
   "No—no live AWS account, `terraform`, or `aws` CLI was connected to my local workstation. All Terraform files, OIDC trust policies, SSM deploy/rollback scripts, and deployment workflows were validated statically via unit tests and secret scans, and `PHASE_8_COMPLETION_REPORT.md` explicitly separates local verification from live AWS deployment."

2. **"Did you run Docker locally?"**
   "`docker compose config -q` and `docker compose --profile monitoring config -q` passed locally, validating every Compose schema and monitoring profile. Live `docker compose up` was blocked locally because the Docker Desktop daemon wasn't running (`C:\` disk space constraint on this machine), so container runtime checks remain configured and queued for CI / Docker host execution."

3. **"What part is production-ready versus production-verified?"**
   "The ML pipeline, MLflow tracking/registry/gates, FastAPI service, API security protections (`413`/`429`/`401`/`504`), bounded drift store, structured logging, and Prometheus metrics are **locally verified end-to-end (`89/89` tests passing, `92%` coverage, real IBM Telco training + `@approved` serving parity)**. Live multi-container Docker runtime, Trivy CI execution, and AWS EC2/CloudWatch infrastructure are **implemented and statically checked, not live-verified**."

4. **"What is the biggest weakness?"**
   "Two honest operational weaknesses in the current single-node scope: (a) local Docker daemon + live AWS smoke testing haven't run against real cloud instances yet, and (b) EC2 exposes direct HTTP on port `8000` with in-process rate limiting and SQLite telemetry rather than TLS-terminated multi-instance load balancing."

5. **"What would break first at scale?"**
   "First, Prometheus/metric-poll or heavy concurrent batches on a single `t3.small` Uvicorn worker would hit CPU bounds; second, adding a second EC2 instance would split in-process rate-limit buckets and SQLite monitoring windows per node unless moved to shared PostgreSQL + gateway rate limiting."

6. **"Why didn't you use Kubernetes?"**
   "A single tabular scikit-learn `Pipeline` (`~34 ms` prediction latency) does not justify EKS control-plane cost, node-group ops, or Ingress complexity. Single-EC2 + Docker Compose keeps the design understandable, reproducible, and easy to promote to ECS/EKS later if multi-service workloads justify it."

7. **"Why didn't you use Redis?"**
   "Running Redis on a single EC2 instance just to store in-memory rate-limit timestamps adds an extra failure domain and memory footprint with zero coordination benefit on a 1-node deployment."

8. **"Why SQLite for monitoring?"**
   "Using a thread-safe SQLite WAL file capped at `5,000` rows gives durable rolling telemetry across container restarts (via `monitoring-data` volume) with zero network latency in the scoring path—while still allowing predictions to return `200` if monitoring writes degrade."

9. **"Why not XGBoost?"**
   "I tested XGBoost (`0.6665` CV PR-AUC, `0.7793` CV Recall) alongside balanced Logistic Regression (`0.6703` CV PR-AUC, `0.7953` CV Recall) under identical 5-fold Stratified CV. Selecting XGBoost anyway would ignore empirical validation metrics and the project's simplicity rule."

---

## H. Verified Final Project Metrics Reference

| Metric / Verification Item | Verified Value | Scope / Source |
| :--- | :--- | :--- |
| **Dataset (`Telco-Customer-Churn.csv`)** | `7,043` rows, `21` cols (`19` predictive features), `26.54%` Churn, `SHA-256: 16320c9c...` | Phase 1–2 (`artifacts/reports/training_report.json`) |
| **Selected Model** | `LogisticRegression` (`complexity_rank=1`, `seed=42`) | Phase 1 (`artifacts/metrics/model_comparison.json`) |
| **5-Fold CV Performance (`5,634` rows)** | `PR-AUC: 0.6703 ± 0.0209`, `Recall: 0.7953 ± 0.0380`, `ROC-AUC: 0.8492 ± 0.0120` | Phase 1–2 (`ml_platform.training.train`) |
| **Final Test Performance (`1,409` rows)** | `PR-AUC: 0.6703`, `Recall: 0.7861`, `ROC-AUC: 0.8477`, `Precision: 0.5113`, `F1: 0.6196`, `Accuracy: 0.7438` (`TN=754, FP=281, FN=80, TP=294`) | Phase 1–2 (`artifacts/metrics/final_metrics.json`) |
| **Local FastAPI Serving Latency** | Startup load `3,436.0 ms`; Single HTTP `34.24 ms`; 25-row batch `38.93 ms`; `0.0` parity delta | Phase 3 (`PHASE_3_COMPLETION_REPORT.md`) |
| **Test Suite & Coverage** | `89 passed`, `92%` coverage (`2,280` statements) | Local `.venv\Scripts\pytest.exe` (Phase 8) |
| **Static Quality & Secrets** | Ruff `0` errors (`91` files formatted), Mypy `0` errors (`35` files), Secrets `0` violations | Local tools + `scripts/ci_check_secrets.py` |
| **Docker Compose Schemas** | `docker compose config -q` & `--profile monitoring config -q` exit `0` | Local Compose CLI |
| **Observability Baseline** | `artifacts/monitoring/reference_baseline.json` (`7,542` bytes, model v2, `positive_rate=0.403805`) | Phase 7 (`ml_platform.monitoring.baseline`) |
