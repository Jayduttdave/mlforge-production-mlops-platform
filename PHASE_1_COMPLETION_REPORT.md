# Phase 1 Completion Report — ML Foundation & Reproducible Training

**Project:** MLForge — Production ML + MLOps + Cloud Platform  
**Use Case:** Customer Churn / Retention Prediction  
**Phase Completed:** Phase 1 — ML Foundation & Reproducible Training  
**Status:** Complete

---

## 1. Files Created / Modified

| Path | Role |
| :--- | :--- |
| [pyproject.toml](pyproject.toml) | Python 3.12 package configuration, core/dev dependencies, Ruff, Mypy, and Pytest settings |
| [uv.lock](uv.lock) | Resolved dependency lockfile (`38` packages) |
| [.gitignore](.gitignore) | Ignores `.venv/`, `data/raw/`, `artifacts/`, `.env`, caches, and build outputs |
| [.env.example](.env.example) | Environment variable override template (`MLFORGE_*`, zero secrets) |
| [configs/training/default.yaml](configs/training/default.yaml) | Versioned Phase 1 training, schema, split, hyperparameter, and selection configuration |
| [scripts/download_data.py](scripts/download_data.py) | Reproducible acquisition script for the public IBM Telco Customer Churn CSV |
| [src/ml_platform/__init__.py](src/ml_platform/__init__.py) | Package root (`__version__ = "0.1.0"`) |
| [src/ml_platform/config/settings.py](src/ml_platform/config/settings.py) | Pydantic `EnvSettings` and `TrainingConfig` YAML loader |
| [src/ml_platform/data/ingestion.py](src/ml_platform/data/ingestion.py) | Format-validated CSV/Parquet dataset loader (`load_dataset`) |
| [src/ml_platform/data/schema.py](src/ml_platform/data/schema.py) | `DatasetSchema` and target/identifier leakage-prevention splitter (`separate_features_and_target`) |
| [src/ml_platform/data/validation.py](src/ml_platform/data/validation.py) | Deterministic dataset quality and schema validator (`ValidationResult`) |
| [src/ml_platform/features/preprocessing.py](src/ml_platform/features/preprocessing.py) | Reusable `ChurnDataCleaner` and `ColumnTransformer` preprocessing pipeline |
| [src/ml_platform/models/candidates.py](src/ml_platform/models/candidates.py) | Centralized candidate factory (`get_candidate_models`) for all 4 classifiers |
| [src/ml_platform/evaluation/metrics.py](src/ml_platform/evaluation/metrics.py) | Binary churn metrics (`compute_classification_metrics`) and confusion matrix |
| [src/ml_platform/training/train.py](src/ml_platform/training/train.py) | Deterministic training pipeline and CLI (`python -m ml_platform.training.train`) |
| [src/ml_platform/utils/reproducibility.py](src/ml_platform/utils/reproducibility.py) | Global seeding, SHA-256 dataset fingerprinting, Git & environment metadata capture |
| [tests/conftest.py](tests/conftest.py) | Deterministic synthetic Telco-like churn fixtures for fast unit/ML tests |
| [tests/unit/test_config.py](tests/unit/test_config.py) | Unit tests for YAML config and environment overrides |
| [tests/unit/test_ingestion.py](tests/unit/test_ingestion.py) | Unit tests for ingestion error handling and CSV loading |
| [tests/unit/test_validation.py](tests/unit/test_validation.py) | Unit tests for empty data, missing/invalid target, duplicates, missingness, bad numerics |
| [tests/unit/test_features.py](tests/unit/test_features.py) | Unit tests for numeric coercion, imputation, and unseen category handling |
| [tests/unit/test_models.py](tests/unit/test_models.py) | Unit tests for candidate instantiation, fit, prediction, and probability bounds |
| [tests/unit/test_metrics.py](tests/unit/test_metrics.py) | Unit tests for metric calculations and invalid-input guards |
| [tests/unit/test_reproducibility.py](tests/unit/test_reproducibility.py) | Unit tests for seeding, SHA-256 hashing, and metadata helpers |
| [tests/ml/test_no_leakage.py](tests/ml/test_no_leakage.py) | ML tests verifying target/ID exclusion and train-only preprocessor fitting |
| [tests/ml/test_model_output.py](tests/ml/test_model_output.py) | ML tests verifying serialized `.joblib` pipeline prediction shape and `[0, 1]` probability range |
| [tests/ml/test_training_pipeline.py](tests/ml/test_training_pipeline.py) | End-to-end training artifact generation and repeated-run determinism tests |
| [README.md](README.md) | Updated with Phase 1 setup, commands, dataset notes, and artifact documentation |
| [PHASE_1_COMPLETION_REPORT.md](PHASE_1_COMPLETION_REPORT.md) | This completion report |

*(Generated local runtime artifacts under `artifacts/` and raw CSV under `data/raw/` are gitignored by design.)*

---

## 2. Dataset Used

- **Source:** Public IBM Telco Customer Churn dataset (`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`), downloaded via `scripts/download_data.py` to `data/raw/telco_customer_churn.csv`.
- **SHA-256 Fingerprint:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- **Rows:** `7,043`
- **Columns:** `21` total (`19` predictive feature columns + `1` identifier column `customerID` + `1` binary target column `Churn`).
- **Target Distribution (`Churn`):**
  - `No` (`0`): `5,174` (`73.46%`)
  - `Yes` (`1`): `1,869` (`26.54%`)
  - Moderate class imbalance (`~1 : 2.77`), addressed via `class_weight="balanced"` (`LogisticRegression`, `RandomForestClassifier`) and `scale_pos_weight=2.768562` computed strictly from the development split (`XGBClassifier`), plus threshold-independent **PR-AUC** evaluation. Synthetic oversampling (SMOTE) was intentionally omitted because moderate imbalance is well handled by class weighting without distorting calibrated probability estimates.
- **Notable Data-Quality Findings:**
  1. `TotalCharges` is stored as string in the raw CSV and contains `11` whitespace-only (`" "`) values corresponding to new customers with `tenure == 0`. `ChurnDataCleaner` coerces blank strings to `NaN` inside the `sklearn` pipeline so median imputation fits strictly on training folds.
  2. `40` rows share identical feature values after excluding `customerID` (flagged as a non-fatal validation warning; `customerID` itself has `7,043` unique values).
  3. **Phase 0 Refinement Note:** Phase 0 used illustrative column names (`tenure_months`, `monthly_charges`, `churn`); Phase 1 schemas map cleanly to the actual IBM Telco columns (`customerID`, `tenure`, `MonthlyCharges`, `TotalCharges`, `Churn`).

---

## 3. ML Pipeline

```text
ingestion -> validation -> split -> preprocessing -> training -> cross-validation -> selection -> final test
```

1. **Ingestion (`load_dataset`):** Validates file existence/extension (`.csv`/`.parquet`) and computes SHA-256 fingerprint.
2. **Validation (`validate_dataset`):** Checks row count (`>= 100`), required columns, empty columns, target validity/both-class presence, numeric coercibility, missingness ceilings (`<= 30%`), constant columns, and duplicate rows.
3. **Target Separation & Split (`separate_features_and_target` + `train_test_split`):** Strips `Churn` and `customerID` before splitting into `80%` development (`5,634` rows, positive rate `0.2654`) and `20%` untouched final holdout test (`1,409` rows, positive rate `0.2654`), stratified on `Churn` with `seed=42`.
4. **Preprocessing (`build_preprocessor`):** Wraps `ChurnDataCleaner` (numeric coercion, categorical string normalization, stateless `charges_per_tenure_month` feature) and `ColumnTransformer` (median imputation + optional `StandardScaler` for linear models; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`).
5. **Cross-Validation (`StratifiedKFold`, `k=5`, `seed=42`):** Clones and fits each candidate's full `Pipeline` per fold on the development split only—ensuring validation/test rows never influence imputer, scaler, or encoder state.
6. **Selection (`select_best_candidate`):** Filters candidates meeting `min_recall_floor=0.50`, finds highest CV `PR-AUC`, and applies `tie_tolerance=0.005` favoring simpler models (`complexity_rank`) when PR-AUC differences are negligible.
7. **Final Test Evaluation:** Fits the winning candidate once on full `X_dev, y_dev` and evaluates once on untouched `X_test, y_test`, saving `artifacts/models/best_model.joblib`, `artifacts/metrics/model_comparison.json`, `artifacts/metrics/final_metrics.json`, and `artifacts/reports/training_report.json`.

---

## 4. Model Results

All values below are exact outputs from `.venv\Scripts\python.exe -m ml_platform.training.train` (`seed=42`, `5`-fold Stratified CV on `5,634` development rows, final holdout evaluation on `1,409` untouched test rows):

| Model | CV PR-AUC (mean ± std) | CV Recall (mean ± std) | CV ROC-AUC (mean ± std) | Final Test PR-AUC | Final Test Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** *(Selected)* | **0.6703 ± 0.0209** | **0.7953 ± 0.0380** | **0.8492 ± 0.0120** | **0.6703** | **0.7861** |
| Random Forest | 0.6632 ± 0.0199 | 0.7692 ± 0.0262 | 0.8472 ± 0.0094 | *Not evaluated (not selected)* | *Not evaluated (not selected)* |
| Gradient Boosting | 0.6697 ± 0.0225 | 0.5338 ± 0.0247 | 0.8500 ± 0.0111 | *Not evaluated (not selected)* | *Not evaluated (not selected)* |
| XGBoost | 0.6665 ± 0.0181 | 0.7793 ± 0.0253 | 0.8475 ± 0.0106 | *Not evaluated (not selected)* | *Not evaluated (not selected)* |

*Additional Final Test Metrics for Logistic Regression (`threshold = 0.50`):*
- **ROC-AUC:** `0.8477`
- **Precision:** `0.5113`
- **F1-Score:** `0.6196`
- **Accuracy:** `0.7438`
- **Confusion Matrix (`1,409` test rows):** `TN=754`, `FP=281`, `FN=80`, `TP=294`

*(Note: Non-selected candidates were intentionally NOT evaluated on the final holdout test set to preserve strict separation between model selection and final unbiased evaluation.)*

---

## 5. Selected Model

**Selected Candidate:** **Logistic Regression** (`complexity_rank=1`)

**Why It Was Selected:**
1. On this 19-feature tabular churn dataset, **Logistic Regression** achieved the **highest CV PR-AUC (`0.6703`)** and **highest CV Recall (`0.7953`)** across all four candidates.
2. With `class_weight="balanced"`, Logistic Regression outperforms un-weighted `GradientBoostingClassifier` substantially on Churn Recall (`0.7953` vs `0.5338`) and edges out `XGBoost` (`0.6665` PR-AUC, `0.7793` Recall) and `Random Forest` (`0.6632` PR-AUC, `0.7692` Recall).
3. Per our selection policy, when performance is top-tier or within `tie_tolerance=0.005`, the **simpler, faster, more interpretable model** is preferred rather than forcing XGBoost without empirical justification.
4. Generalization held cleanly on the untouched holdout set (`Test PR-AUC=0.6703` vs `CV=0.6703`; `Test Recall=0.7861` vs `CV=0.7953`).

---

## 6. Reproducibility

- **Central Random Seed:** `seed=42` controls `PYTHONHASHSEED`, Python `random`, `numpy`, `train_test_split`, `StratifiedKFold`, and all candidate model `random_state` parameters.
- **Dataset Fingerprint:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` (recorded in `training_report.json`).
- **Git Metadata:** `get_git_metadata()` recorded `"is_git_repo": false, "commit_sha": null, "is_dirty": null` because `.git` is not initialized in this workspace folder yet.
- **Dependency Lock:** Exact package versions pinned in [uv.lock](uv.lock) (`python==3.12.0`, `numpy==2.5.5`, `pandas==2.3.3`, `scikit-learn==1.10.0`, `xgboost==2.1.4`).
- **Deterministic Verification:** Executed `.venv\Scripts\python.exe -m ml_platform.training.train` twice independently (`artifacts/` vs `artifacts_verify/`); string comparison confirmed `model_comparison.json` and `final_metrics.json` were **100% identical**.

---

## 7. Testing & Quality Checks

All checks were executed after the final code edit:

| Check | Command | Result |
| :--- | :--- | :--- |
| **Pytest + Coverage** | `.venv\Scripts\pytest.exe` | **28 passed in 15.21s**, **91% line coverage** (`598` statements, `51` missed) across `src/ml_platform` |
| **Ruff Lint** | `.venv\Scripts\ruff.exe check .` | **All checks passed** (`0` errors) |
| **Ruff Format** | `.venv\Scripts\ruff.exe format --check .` | **36 files already formatted** |
| **Mypy Strict Typing** | `.venv\Scripts\mypy.exe src` | **Success: no issues found in 17 source files** |
| **Training Pipeline** | `.venv\Scripts\python.exe -m ml_platform.training.train` | Exited `0`; generated `best_model.joblib`, `model_comparison.json`, `final_metrics.json`, `training_report.json`; repeated run produced identical metrics |

---

## 8. Security & Data Considerations

- Zero secrets, API keys, or cloud credentials exist in source code or configs; `.env` and `data/raw/` are gitignored.
- No external cloud services, APIs, or telemetry endpoints are contacted during training or testing (only the explicit `scripts/download_data.py` CLI fetches the public IBM CSV).
- `customerID` is stripped before preprocessing and never passed to model features or stored in trained estimators.

---

## 9. Phase Boundaries

```text
Phase 1 complete.

Phase 2–9 not implemented.
```

Verified zero implementations of MLflow, FastAPI, Docker, GitHub Actions, AWS (`S3`, `ECR`, `EC2`, `IAM`, `CloudWatch`), Prometheus, Grafana, drift monitoring, or Kubernetes exist in the repository.

---

## 10. Known Limitations

- **No Experiment Tracking or Model Registry Yet:** Metrics and models are written strictly to local JSON/Joblib files; MLflow integration is deferred to Phase 2.
- **Default Probability Threshold (`0.50`):** Decision threshold is currently fixed at `0.50`; threshold calibration/cost-curve tuning on CV/validation probabilities can be explored in Phase 2 experiments.
- **No Git Repository Initialized:** Git commit SHA capture returned `null` because `git init` has not been run in the workspace yet.
- **No Serving API / Containerization / Cloud Deployment Yet:** Deferred to Phases 3–8 as planned.

---

## 11. Phase 2 Handoff

Phase 2 (**MLflow & Experiment Management**) will consume the Phase 1 foundation directly without rewriting ML logic:
1. Wrap `run_training(config)` and `evaluate_candidate_cv(...)` in `src/ml_platform/training/train.py` with MLflow experiment run logging (parameters from `TrainingConfig`, CV + final test metrics from `EvaluationMetrics`, dataset `sha256` tag, environment/Git metadata tags, and config YAML artifact).
2. Log the complete `sklearn.pipeline.Pipeline` (`best_model.joblib` equivalent) with an inferred MLflow input/output signature (`Schema` + `sample_input`) so preprocessing and model remain bundled together.
3. Implement candidate validation gates and MLflow Model Registry registration/aliasing (`@candidate`, `@approved`, `@production`) for Phase 3 FastAPI loading.
