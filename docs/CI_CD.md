# CI/CD & Automated MLOps (`docs/CI_CD.md`)

This document describes the Phase 5 **GitHub Actions** CI pipeline for **MLForge**, enforcing code quality, automated testing, ML regression/reproducibility gates, dependency and container security, and full-stack Docker Compose integration smoke tests.

---

## 1. CI Architecture

```text
Git Push / Pull Request (main)
              │
              ▼
         [quality]  (Secrets/Context Hygiene, Ruff Lint, Ruff Format, Mypy)
              │
      ┌───────┼───────────────┐
      ▼       ▼               ▼
   [tests] [docker]      [security]
      │       │               │
      └───────┼───────────────┘
              ▼
        [integration]  (Compose Config -> Build -> Up -> HTTP Smoke & Schema Tests)
              │
              ▼
        Compose Down -v
```

---

## 2. GitHub Actions Workflow (`.github/workflows/ci.yml`)

- **Triggers:** `pull_request` and `push` targeting `main`.
- **Runtime:** `ubuntu-latest`, Python `3.12`, `uv` dependency management (`uv sync --frozen --extra dev` against `pyproject.toml` + `uv.lock`).
- **Permissions:** Top-level `permissions: contents: read` (least privilege; zero AWS credentials or registry push tokens in Phase 5).
- **Concurrency:** Cancels superseded in-progress runs per ref (`${{ github.workflow }}-${{ github.ref }}`).

---

## 3. Quality Gates (`quality` job)

1. **Secret & Build-Context Hygiene (`scripts/ci_check_secrets.py`):** Fails if `.env` (other than `.env.example`) exists, `.dockerignore` drops `.env` / `mlflow.db` / `data/raw`, or accidental key patterns appear.
2. **Ruff Lint (`ruff check .`):** Zero lint errors across `src/`, `tests/`, `scripts/`.
3. **Ruff Format (`ruff format --check .`):** Deterministic code formatting check.
4. **Mypy (`mypy src`):** Strict static type checking across `src/ml_platform`.

---

## 4. Test Execution (`tests` job)

Runs the full `pytest` suite (`tests/unit`, `tests/ml`, `tests/api`, `tests/integration`) with JUnit XML (`test-results/junit.xml`) and XML/terminal coverage (`test-results/coverage.xml`) without altering tests or thresholds.

---

## 5. ML Quality & Reproducibility Gates (`scripts/ci_ml_quality_gate.py`)

After explicitly downloading and verifying the IBM Telco Customer Churn dataset (`scripts/download_data.py --expected-sha256 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`), `ci_ml_quality_gate.py` runs tracked training **twice** into a temporary local MLflow SQLite store and verifies:
- Dataset SHA-256 matches `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- Feature count equals `19` (`customerID` and `Churn` excluded from MLflow signature).
- `test_recall >= 0.50` and `test_pr_auc` / `test_roc_auc` are finite and strictly positive.
- All 4 MLflow validation gates pass and `@approved` alias is assigned.
- Selected model key, `PR-AUC`, and `Recall` remain deterministic (`abs_tol=1e-6`) across repeated runs.

---

## 6. Docker Build (`docker` job)

- Uses `docker/setup-buildx-action@v4` and `docker/build-push-action@v7` against the existing multi-stage `Dockerfile`.
- Uses GitHub Actions Buildx cache (`cache-from: type=gha`, `cache-to: type=gha,mode=max`).
- Verifies non-root runtime user (`whoami` == `appuser`) and verifies `GET /health` + `GET /` on the standalone API container (without faking `/ready` when MLflow is absent).

---

## 7. Image Tagging

Every CI build tags the image immutably with the commit SHA:
```text
mlforge-api:${{ github.sha }}
```
Images are **not** pushed to ECR or any remote registry in Phase 5.

---

## 8. Security & Trivy Scan (`security` job)

- **Dependency Audit:** Exports frozen runtime dependencies (`uv export --frozen --no-dev --no-hashes --no-emit-project`) and runs `pip-audit`. *(Limitation: transitive CVEs in upstream packages such as `mlflow` or `aiohttp` may require upstream bumps or documented review; Dependabot is configured in `.github/dependabot.yml` for weekly `pip`, `docker`, and `github-actions` updates.)*
- **Container Scan (`aquasecurity/trivy-action@0.36.0`):**
  - `CRITICAL` -> **fail** (`exit-code: "1"`, `ignore-unfixed: true`)
  - `HIGH` (fixable) -> **fail** (`exit-code: "1"`, `ignore-unfixed: true`)
  - `MEDIUM` / `LOW` -> **report** (`exit-code: "0"`)

---

## 9. Compose Integration Test (`integration` job)

Runs the full Phase 4 stack (`postgres` -> `mlflow` -> `mlflow-init` -> `api`):
1. `docker compose config -q`
2. `docker compose build && docker compose up -d`
3. Executes `scripts/ci_smoke_test.py`
4. Always cleans up runner state with `docker compose down -v` *(Note: `down -v` is for CI runner cleanup only; local persistence testing uses `docker compose down && docker compose up -d` without `-v`).*

---

## 10. Smoke & Schema Regression Tests (`scripts/ci_smoke_test.py`)

Against `http://127.0.0.1:8000`:
- Polls `GET /ready` (`200`, `model_loaded: true`) and checks `GET /health` (`200`, `{"status": "ok"}`).
- Validates `GET /api/v1/model/info` (`MLForge-Churn-Model`, `alias: approved`, `19` signature inputs, no `customerID`/`Churn`).
- Sends canonical 19-feature `POST /api/v1/predict` (`200`, `prediction in {0, 1}`, `0 <= probability <= 1`, version matches `/ready`).
- Verifies schema regression protection: requests containing `customerID` or missing `Contract` must return `422` (`VALIDATION_ERROR`).

---

## 11. Artifacts & Failure Debugging

- `tests` uploads `test-results/` (`junit.xml`, `coverage.xml`) via `actions/upload-artifact@v4` (`if: always()`).
- `integration` collects `docker compose ps` and full logs (`api`, `mlflow`, `postgres`, `mlflow-init`) into `compose-logs/` and uploads `compose-failure-logs` whenever `integration` fails (`if: failure()`).

---

## 12. Recommended Branch Protection Rules

When pushing to GitHub, configure branch protection on `main` requiring all 5 status checks:
- `Quality`
- `Tests`
- `Docker`
- `Security`
- `Integration`

---

## 13. Security Considerations

- Zero AWS/cloud credentials or `.env` files in CI.
- Minimal `GITHUB_TOKEN` permissions (`contents: read`).
- Application containers never mount `/var/run/docker.sock` and run non-root (`appuser`).

---

## 14. Future Phase 6 Extension

Phase 6 (**AWS Cloud Deployment**) will extend this workflow with a `deploy` job on `main` push (`needs: [integration]`): OIDC role assumption, pushing `mlforge-api:${{ github.sha }}` to Amazon ECR, deploying to EC2, and running post-deploy smoke tests.
