# Phase 2 Completion Report — MLflow & Experiment Management

**Project:** MLForge — Production ML + MLOps + Cloud Platform  
**Use Case:** Customer Churn / Retention Prediction  
**Phase Completed:** Phase 2 — MLflow & Experiment Management  

---

## 1. Status

**Phase 2 — COMPLETE**

---

## 2. Implementation Summary

Phase 2 wrapped the deterministic Phase 1 training pipeline with **MLflow Experiment Tracking**, **Dataset & Environment Lineage**, **Model Signatures**, **Model Registry**, **Validation Gates**, and **Controlled Registry Aliases**:

| File Created / Modified | Purpose |
| :--- | :--- |
| [pyproject.toml](pyproject.toml) | Added pinned `mlflow>=2.19.0,<3.0.0` and `sqlalchemy>=2.0.0,<2.1.0`; added `mlflow.*` mypy override |
| [uv.lock](uv.lock) | Updated dependency lockfile (`mlflow==2.22.5`, `sqlalchemy==2.0.59`, `97` resolved packages) |
| [.gitignore](.gitignore) | Added `mlruns/`, `mlartifacts/`, `mlflow.db`, `mlflow.db-*` |
| [.env.example](.env.example) | Documented `MLFORGE_MLFLOW_*` environment overrides |
| [configs/training/default.yaml](configs/training/default.yaml) | Added `mlflow:` section (`sqlite:///mlflow.db`, `mlartifacts`, `MLForge-Churn`, `MLForge-Churn-Model`, `promote_to_production: false`) |
| [src/ml_platform/config/settings.py](src/ml_platform/config/settings.py) | Added `MlflowConfig` and `MLFORGE_MLFLOW_*` env overrides |
| [src/ml_platform/config/__init__.py](src/ml_platform/config/__init__.py) | Exported `MlflowConfig` |
| [src/ml_platform/utils/reproducibility.py](src/ml_platform/utils/reproducibility.py) | Added `mlflow_version` to `get_environment_metadata()` |
| [src/ml_platform/mlops/__init__.py](src/ml_platform/mlops/__init__.py) | Exported MLflow tracking, registry alias, and gate APIs |
| [src/ml_platform/mlops/gates.py](src/ml_platform/mlops/gates.py) | Implemented 4 explicit validation gates (`GateCheckResult`, `ModelValidationReport`, `evaluate_validation_gates`) |
| [src/ml_platform/mlops/tracking.py](src/ml_platform/mlops/tracking.py) | Implemented parent/nested candidate runs, lineage/config/comparison logging, signature inference, registry registration, and `@candidate`/`@approved` alias lifecycle |
| [src/ml_platform/training/train.py](src/ml_platform/training/train.py) | Integrated `track_and_register_run` into `run_training` plus `--no-mlflow` CLI option |
| [tests/conftest.py](tests/conftest.py) | Disabled MLflow inside fast Phase 1 fixture to keep Phase 1 regression tests isolated |
| [tests/unit/test_mlflow_config.py](tests/unit/test_mlflow_config.py) | Unit tests for MLflow config defaults and env overrides |
| [tests/unit/test_mlflow_gates.py](tests/unit/test_mlflow_gates.py) | Unit tests for all 4 validation gates (pass and failure modes) |
| [tests/integration/test_mlflow_tracking.py](tests/integration/test_mlflow_tracking.py) | End-to-end integration tests for tracking, signatures, registry aliases, gate blocking, and reproducibility |
| [docs/MLFLOW.md](docs/MLFLOW.md) | Comprehensive Phase 2 MLflow architecture and local usage guide |
| [README.md](README.md) | Updated with Phase 2 MLflow workflow, local UI commands, and documentation index |
| [PHASE_2_COMPLETION_REPORT.md](PHASE_2_COMPLETION_REPORT.md) | This completion report |

---

## 3. MLflow Architecture

- **Backend Store:** Local SQLite database (`sqlite:///mlflow.db`) supporting both Experiment Tracking and Model Registry aliases.
- **Artifact Root:** Local directory (`mlartifacts/`) resolved dynamically via `Path.resolve().as_uri()`.
- **Non-Invasive Integration:** MLflow wraps `run_training()` in `src/ml_platform/training/train.py` after deterministic splitting, CV, model selection, and single-pass final test evaluation—leaving Phase 1 ML logic and artifact outputs (`artifacts/models/best_model.joblib`, `model_comparison.json`, `final_metrics.json`, `training_report.json`) intact.

---

## 4. Experiment Tracking

- **Experiment:** `MLForge-Churn` (`experiment_id = "1"`)
- **Run Hierarchy:** Each training invocation creates **1 parent run** (`churn-train-seed-42`) + **4 nested child runs** (`Logistic Regression`, `Random Forest`, `Gradient Boosting`, `XGBoost`), totaling `10` runs across the two verification executions.
  - Latest Parent Run ID: `c1a5c51806894144a619286b0e3b6215`
  - Nested Child Run IDs (latest run):
    - `logistic_regression`: `a5a0fc3ec7834febaf9586d20ca042d1`
    - `random_forest`: `23145524f79c44fa87f5600fd06b97b5`
    - `gradient_boosting`: `b14790ad8dde45c2857cb5f0591a421b`
    - `xgboost`: `202fbeac9cbc45aa99ad1918faf3fd32`
- **Parameters Logged:** Dataset identity, split ratios, `random_seed=42`, `cv_folds=5`, `min_recall_floor=0.50`, `selection_metric=pr_auc`, `dev_scale_pos_weight=2.768562`, environment library/OS versions (`mlflow==2.22.5`, `scikit-learn==1.10.0`, `xgboost==2.1.4`, `pandas==2.3.3`, `numpy==2.5.5`, `python==3.12.0`), and per-candidate `hp_*` hyperparameters + `class_imbalance_strategy`.
- **Metrics Logged:**
  - Child runs: `cv_pr_auc_mean/std`, `cv_recall_mean/std`, `cv_roc_auc_mean/std`, `cv_f1_mean/std`, `cv_precision_mean/std`, `cv_accuracy_mean/std`.
  - Parent run: `test_pr_auc=0.670346`, `test_recall=0.786096`, `test_roc_auc=0.847681`, `test_precision=0.511304`, `test_f1=0.6196`, `test_accuracy=0.74379`, `test_tn=754`, `test_fp=281`, `test_fn=80`, `test_tp=294`.
- **Tags Logged:** `project=MLForge`, `phase=2`, `task=customer_churn`, `dataset=IBM_Telco_Churn`, `pipeline_version=phase_2`, `selection_metric=cv_pr_auc`, `selected_model=logistic_regression`, `model_family=Logistic Regression`, `validation_status=passed`, `git_commit=unavailable`, `git_dirty=unavailable`.
- **Artifacts Logged:**
  - `config/training_config.yaml` (effective serialized config)
  - `reports/model_comparison.md` & `reports/model_comparison.json` (dynamically generated from CV results)
  - `reports/training_report.json`
  - `model/` (complete `sklearn.pipeline.Pipeline` with inferred input/output signature excluding `customerID` and `Churn` + 5-row representative `input_example`).

---

## 5. Dataset Lineage

- **Dataset:** IBM Telco Customer Churn (`data/raw/telco_customer_churn.csv`)
- **Row / Feature Count:** `7,043` rows, `19` predictive features (`customerID` excluded, `Churn` target)
- **Dataset SHA-256:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` (identical to Phase 1)
- **Split Seed:** `42` (`5,634` dev / `1,409` untouched test)

---

## 6. Model Registry

- **Registered Model Name:** `MLForge-Churn-Model`
- **Registered Versions Created:** Version `1` (Run 1) and Version `2` (Run 2)
- **Aliases Assigned (Latest Run v2):** `["candidate", "approved"]`
- **`@production` Alias:** Intentionally **not** auto-assigned (`promote_to_production=false`), reserved for Phase 3+ deployment decisions via `promote_model_alias(...)`.
- **Validation Status Tag:** `validation_status = passed` on both parent run and registered model versions.

---

## 7. Validation Gates

All 4 gates executed on `models:/MLForge-Churn-Model@candidate` (`v2`):

| Gate | Criterion | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| `gate_1_recall` | `test_recall >= 0.50` | `test_recall=0.7861 >= 0.5000` | **PASS** |
| `gate_2_metric_sanity` | Finite, non-NaN PR-AUC, ROC-AUC, Recall in valid bounds | `pr_auc=0.670346`, `roc_auc=0.847681`, `recall=0.786096` | **PASS** |
| `gate_3_artifact_validity` | Load MLflow model & predict valid `[0, 1]` probabilities on 5-row sample | Loaded `models:/MLForge-Churn-Model@candidate`, predicted 5 valid rows | **PASS** |
| `gate_4_reproducibility_metadata` | Non-empty `dataset_sha256`, `seed`, `training_config`, `environment` | All required fields verified present | **PASS** |

---

## 8. Reproducibility

Executed `.venv\Scripts\python.exe -m ml_platform.training.train --config configs/training/default.yaml` twice consecutively:
- **Run 1 (`595afe8f57bd4b8884c42fbd04fd81c1`, `v1`):** `dataset_sha256=16320c9c1ec7...`, selected `logistic_regression`, `test_pr_auc=0.670346`, `test_recall=0.786096`.
- **Run 2 (`c1a5c51806894144a619286b0e3b6215`, `v2`):** `dataset_sha256=16320c9c1ec7...`, selected `logistic_regression`, `test_pr_auc=0.670346`, `test_recall=0.786096`.
- **Model Behavior Check:** Loaded `models:/MLForge-Churn-Model/1` and `models:/MLForge-Churn-Model@approved` (`v2`) and verified `np.allclose(m1.predict_proba(df), m2.predict_proba(df)) == True`.

---

## 9. Test & Quality Check Results

| Check | Command | Result |
| :--- | :--- | :--- |
| **Pytest + Coverage** | `.venv\Scripts\pytest.exe` | **38 passed in 102.87s**, **92% line coverage** (`857` statements, `66` missed) |
| **Ruff Lint** | `.venv\Scripts\ruff.exe check .` | **All checks passed** (`0` errors) |
| **Ruff Format** | `.venv\Scripts\ruff.exe format --check .` | **43 files already formatted** |
| **Mypy Strict Typing** | `.venv\Scripts\mypy.exe src` | **Success: no issues found in 20 source files** |

*(Note: Commands were executed via `.venv\Scripts\...` directly because the local sandbox blocks `uv`'s user cache on `C:`; the `.venv` was synced directly from `uv.lock`.)*

---

## 10. Phase Boundary Verification

Confirmed **Phase 3–9 functionality was NOT implemented**:
- No FastAPI prediction server or REST endpoints
- No Docker / Docker Compose files
- No GitHub Actions workflows
- No AWS (`S3`, `ECR`, `EC2`, `IAM`, `CloudWatch`) infrastructure or SDK code
- No Prometheus, Grafana, drift detection, or Kubernetes manifests

---

## 11. Known Limitations

- **Local SQLite & File Artifact Store:** Tracking (`sqlite:///mlflow.db`) and artifacts (`mlartifacts/`) are local to the workstation; multi-user PostgreSQL + S3 artifact storage is deferred to later phases.
- **Git Commit Unavailable:** `git_commit` is logged as `"unavailable"` because no `.git` repository has been initialized in the project directory.
- **Schema Hint on Integer Column (`SeniorCitizen`):** MLflow logs a standard schema hint warning when `SeniorCitizen` is inferred as integer in `input_example`; `ChurnDataCleaner` safely handles both integer and string inputs at inference time.
- **Package Name Warning on Model Logging:** MLflow warns that local editable/custom package `ml-platform` is not on public PyPI when serializing environment specs; Phase 3/4 containers will install `ml-platform` directly from the repository build.

---

## 12. Phase 3 Handoff

Phase 3 (**Production Model Serving — FastAPI**) will consume the Phase 2 MLflow registry directly:
1. Load the approved model bundle at FastAPI startup using `MLFLOW_TRACKING_URI` and model URI `models:/MLForge-Churn-Model@approved` (or `@production` once promoted via `promote_model_alias`).
2. Read the MLflow model signature (`input_schema`) and registered model version metadata (`model_version`, `run_id`, `dataset_sha256`) to serve `/ready`, `/api/v1/model/info`, `/api/v1/predict`, and `/api/v1/predict/batch`.
3. Pass validated Pydantic request payloads (19 predictive features, excluding `customerID`) directly into the loaded `sklearn` pipeline—guaranteeing zero training-serving preprocessing skew.
