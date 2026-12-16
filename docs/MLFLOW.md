# MLflow & Experiment Management (`docs/MLFLOW.md`)

This document describes the Phase 2 **MLflow** architecture, experiment hierarchy, lineage tracking, model signatures, Model Registry lifecycle, validation gates, and local usage for **MLForge**.

---

## 1. MLflow Architecture

MLflow wraps the Phase 1 deterministic training pipeline without modifying its core splitting, preprocessing, cross-validation, or selection behavior:

```text
Dataset (CSV + SHA-256)
   ↓
Schema & Quality Validation
   ↓
Stratified Split (80% Dev / 20% Untouched Test)
   ↓
Candidate Cross-Validation (5-fold StratifiedKFold) ──▶ Nested Child Runs
   ↓
Model Selection (CV PR-AUC + Recall Floor + Simplicity)
   ↓
Final Test Evaluation (Untouched Test Set) ──────────▶ Parent Run Metrics
   ↓
MLflow Sklearn Pipeline Artifact + Signature ────────▶ Model Registry (vN)
   ↓
@candidate Alias ──▶ Validation Gates ──▶ @approved Alias (or Blocked)
```

- **Backend Store (Local Phase 2):** `sqlite:///mlflow.db` — enables full local Experiment Tracking **and** Model Registry with aliases (`@candidate`, `@approved`, `@production`).
- **Artifact Store (Local Phase 2):** `./mlartifacts/` (resolved dynamically at runtime via `Path.resolve().as_uri()`, zero hardcoded machine paths).
- **Phase Boundary:** Remote PostgreSQL backend and S3 artifact storage are intentionally deferred to later infrastructure phases.

---

## 2. Experiment Structure

All tracked runs log to a single dedicated experiment:

- **Experiment Name:** `MLForge-Churn`

Each execution of `python -m ml_platform.training.train` creates **one parent run** (`churn-train-seed-<seed>`) containing **four nested child runs**—one per candidate model:

```text
MLForge-Churn (Experiment)
└── churn-train-seed-42 (Parent Run)
    ├── Logistic Regression   (Nested Child Run, is_selected=true/false)
    ├── Random Forest         (Nested Child Run)
    ├── Gradient Boosting     (Nested Child Run)
    └── XGBoost               (Nested Child Run)
```

This hierarchy prevents experiment clutter while allowing side-by-side comparison across all candidates and clean parent-level lineage for the winning deployable pipeline.

---

## 3. Logged Parameters

### Parent Run Parameters
- Dataset metadata: `dataset_name`, `dataset_source`, `dataset_row_count`, `dataset_feature_count`, `target_column`, `dataset_sha256`
- Split & selection policy: `random_seed`, `test_size`, `cv_folds`, `dev_rows`, `test_rows`, `dev_scale_pos_weight`, `selection_metric`, `secondary_metric`, `min_recall_floor`, `tie_tolerance`, `decision_threshold`, `config_version`
- Environment versions: `python_version`, `mlflow_version`, `scikit_learn_version`, `xgboost_version`, `pandas_version`, `numpy_version`, `os_platform`

### Child Run Parameters (Per Candidate)
- `model_type`, `random_seed`, `cv_folds`, `test_size`, `min_recall_floor`, `selection_metric`, `decision_threshold`, `class_imbalance_strategy`, `preprocessing_scale_numeric`, `complexity_rank`
- All candidate hyperparameters prefixed with `hp_*` (e.g., `hp_alpha`, `hp_max_iter`, `hp_class_weight`).

---

## 4. Logged Metrics

### Nested Child Runs (Cross-Validation Only)
- `cv_pr_auc_mean`, `cv_pr_auc_std`
- `cv_recall_mean`, `cv_recall_std`
- `cv_roc_auc_mean`, `cv_roc_auc_std`
- `cv_f1_mean`, `cv_f1_std`
- `cv_precision_mean`, `cv_precision_std`
- `cv_accuracy_mean`, `cv_accuracy_std`

### Parent Run (Selected Model Final Evaluation)
- `selected_cv_pr_auc_mean`, `selected_cv_recall_mean`, `selected_cv_roc_auc_mean`
- `test_pr_auc`, `test_recall`, `test_roc_auc`, `test_precision`, `test_f1`, `test_accuracy`
- Confusion matrix counts: `test_tn`, `test_fp`, `test_fn`, `test_tp`

*Strict Holdout Discipline:* Non-selected candidates are **never** evaluated on the final test set.

---

## 5. Logged Artifacts

Each parent run logs:
- `config/training_config.yaml` — The **effective** serialized `TrainingConfig` (including any CLI or `.env` runtime overrides).
- `reports/model_comparison.md` — Markdown comparison table generated dynamically from measured CV results.
- `reports/model_comparison.json` — Structured CV comparison and selection rationale.
- `reports/training_report.json` — Complete Phase 1/2 report snapshot.
- `model/` — Complete serialized Scikit-learn `Pipeline` (`ChurnDataCleaner` + `ColumnTransformer` + winning classifier) logged via `mlflow.sklearn.log_model`.

---

## 6. Dataset Lineage & Run Tags

Every parent run records `dataset_sha256` matching the Phase 1 SHA-256 fingerprint (`16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` for the IBM Telco Customer Churn CSV), alongside searchable run tags:

- `project = MLForge`
- `phase = 2`
- `task = customer_churn`
- `dataset = IBM_Telco_Churn`
- `pipeline_version = phase_2`
- `selection_metric = cv_pr_auc`
- `selected_model` / `model_family`
- `validation_status = passed | failed`
- `git_commit` (actual Git commit SHA, or `"unavailable"` when not in a Git repository)

---

## 7. Model Signatures

Model signatures are inferred automatically via `mlflow.models.infer_signature(input_example, sample_proba)` using a 5-row representative slice of `X_dev`.
- **Input Schema:** Strictly the `19` predictive Telco features (`tenure`, `MonthlyCharges`, `TotalCharges`, `gender`, ..., `PaymentMethod`). Neither `customerID` nor `Churn` is exposed.
- **Output Schema:** Two-column probability array `[P(no_churn), P(churn)]` from `predict_proba`.

---

## 8. Model Registry & Alias Lifecycle

- **Registered Model Name:** `MLForge-Churn-Model`
- **Aliases Used:**
  - `@candidate` — Assigned immediately upon registering the selected pipeline version.
  - `@approved` — Assigned **only** if all 4 validation gates pass.
  - `@production` — Reserved for controlled deployment promotion (`promote_model_alias(...)`); **not** auto-assigned during Phase 2 training (`promote_to_production: false` by default).

```text
New Registered Version -> @candidate -> [4 Validation Gates] -> @approved -> (Phase 3+ Deploy) -> @production
```

---

## 9. Model Validation Gates

Implemented in `src/ml_platform/mlops/gates.py`:

| Gate | Rule | On Failure |
| :--- | :--- | :--- |
| **Gate 1 — Recall** | `test_recall >= min_recall_floor` (`0.50`) | Blocks `@approved` |
| **Gate 2 — Metric Sanity** | `pr_auc`, `roc_auc`, `recall` finite, non-NaN, in valid bounds (`pr_auc > 0`, `roc_auc > 0`) | Blocks `@approved` |
| **Gate 3 — Artifact Validity** | Loads `models:/MLForge-Churn-Model@candidate` via `mlflow.sklearn.load_model` and verifies `[0, 1]` predictions on sample input | Blocks `@approved` |
| **Gate 4 — Reproducibility Metadata** | Confirms non-empty `dataset_sha256`, `seed`, `training_config`, and all `environment` library/OS versions | Blocks `@approved` |

---

## 10. Reproducibility

Running tracked training multiple times with the same dataset, config, and `seed=42` produces distinct MLflow `run_id`s and incrementing registry versions (`v1`, `v2`, ...), while guaranteeing identical `dataset_sha256`, selected model, CV/final test metrics, and `predict_proba` outputs.

---

## 11. Local Usage

### Run Tracked Training
```bash
# Default (MLflow enabled -> sqlite:///mlflow.db + ./mlartifacts)
.venv/Scripts/python.exe -m ml_platform.training.train --config configs/training/default.yaml

# Optional: run Phase 1 locally without MLflow
.venv/Scripts/python.exe -m ml_platform.training.train --no-mlflow
```

### Start Local MLflow UI
```bash
.venv/Scripts/mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
```
Then open `http://127.0.0.1:5000` in a browser to inspect `MLForge-Churn` runs, nested candidate metrics, artifacts, and `MLForge-Churn-Model` registry versions/aliases.
