# ML Lifecycle Design

This document details the end-to-end machine learning lifecycle for **Customer Churn / Retention Prediction**, covering data ingestion, candidate model selection, experiment tracking, production deployment, drift detection, and continuous retraining.

---

## 1. End-to-End ML Lifecycle

```mermaid
flowchart TD
    Data["1. Raw Dataset (S3 Versioned Snapshot)"] --> Validate["2. Schema & Data Quality Validation"]
    Validate --> Split["3. Stratified Train / Val / Test Split"]
    Split --> Train["4. Preprocessing & Model Training"]
    Train --> Evaluate["5. Evaluation (PR-AUC, Recall, ROC-AUC, F1)"]
    Evaluate --> Track["6. Track Experiment in MLflow"]
    Track --> Gate{"7. Passes Promotion Gates?"}
    Gate -- No --> Iterate["Log Findings & Iterate Config/Features"]
    Gate -- Yes --> Register["8. Register Model Version in MLflow"]
    Register --> Approve["9. Approve & Promote to Production"]
    Approve --> Deploy["10. Deploy FastAPI Container to EC2"]
    Deploy --> Monitor["11. Monitor API & Prediction Telemetry"]
    Monitor --> Drift{"12. Data / Prediction Drift Detected?"}
    Drift -- No --> Monitor
    Drift -- Yes --> Retrain["13. Trigger Retraining Pipeline"]
    Retrain --> RegisterNew["14. Register New Candidate Version"]
    RegisterNew --> PromoteOrRollback{"15. Outperforms Current Prod?"}
    PromoteOrRollback -- Yes --> Approve
    PromoteOrRollback -- No --> Rollback["Keep / Rollback to Stable Production Version"]
```

---

## 2. Lifecycle Stage Specifications

### Stage 1–3: Data Ingestion, Validation & Splitting
1. **Ingestion:** Training reads a versioned raw dataset snapshot (e.g., Telco/SaaS customer churn CSV/Parquet) from S3 (or configured local path during Phase 1 development) and computes its SHA-256 fingerprint.
2. **Validation:** Automated schema and quality checks verify column names, types, null thresholds, duplicate keys, and valid value ranges before any transformation.
3. **Splitting:** The validated dataset is split deterministically (`70%` train, `15%` validation, `15%` test) stratified on `churn` (or chronologically if temporal columns exist). The test split is held out strictly for final unbiased evaluation of selected candidates.

### Stage 4–5: Feature Engineering, Training & Model Selection
Model selection is **evidence-driven** rather than assuming XGBoost wins automatically:

| Candidate Model | Role in Benchmark | Rationale |
| :--- | :--- | :--- |
| **Logistic Regression** | Interpretable Baseline | Fast, calibrated linear baseline; establishes minimum viable PR-AUC & Recall floor |
| **Random Forest** | Bagged Tree Baseline | Captures non-linear interactions with low sensitivity to feature scaling |
| **Gradient Boosting (Sklearn)** | Boosted Baseline | Sequential error-correcting trees for structured tabular signals |
| **XGBoost** | Primary High-Capacity Candidate | Regularized gradient boosting with native missing-value handling and fast CPU execution |

**Selection Protocol:**
1. All candidates use the same train/validation/test split and identical evaluation pipeline.
2. Hyperparameters are defined explicitly in versioned YAML configs (not ad-hoc notebook cells).
3. Candidates are compared on **Validation PR-AUC** (primary), **Recall at operational precision floor**, **ROC-AUC**, and **inference latency**.
4. Only the top-performing model on the validation split is evaluated on the locked test split to verify generalization before registration.

### Stage 6–9: Experiment Tracking, Registration & Approval
- **Experiment Tracking:** Every run (including failed or suboptimal baselines) logs hyperparameters, cross-validation/validation/test metrics, confusion matrix plots, feature importance, config YAML, dataset SHA-256, and Git SHA.
- **Registration & Approval:** Only runs passing automated evaluation gates (beating the Logistic Regression floor and meeting minimum PR-AUC/Recall thresholds) are registered into the MLflow Model Registry and promoted toward `Production` (detailed in `docs/MLOPS_STRATEGY.md`).

### Stage 10–11: Production Serving & Operational Telemetry
- The FastAPI service loads the `@production` model artifact from MLflow/S3 at startup.
- Every prediction emits structured telemetry (`model_version`, `latency_ms`, `churn_probability`, status) and anonymized feature snapshots for offline drift analysis.

### Stage 12–15: Drift Detection, Retraining & Rollback
Production models degrade as customer behavior, pricing, and macro conditions shift.

#### What Is Monitored for Drift
1. **Covariate / Feature Drift (Data Drift):** Shifts in input feature distributions compared to the training reference dataset (e.g., `tenure_months`, `monthly_charges`, `contract_type` proportions).
2. **Prediction Drift:** Shifts in predicted `churn_probability` distribution or positive prediction rate compared to the validation baseline.
3. **Concept Drift (Delayed Label Evaluation):** When actual churn outcomes become available (e.g., 30/60/90 days post-prediction), realized PR-AUC and Recall are recomputed against ground truth.

#### Detection Methods & Thresholds (Phase 7 Design)
- **Numerical Features:** Population Stability Index (`PSI`) and Kolmogorov-Smirnov (`KS`) / Wasserstein distance (via Evidently or SciPy statistical checks).
  - Warning threshold: `PSI >= 0.10` or `KS p-value < 0.05` on key features.
  - Actionable drift threshold: `PSI >= 0.25` across >= 20% of monitored features or significant prediction shift.
- **Categorical Features:** Chi-square / Jensen-Shannon divergence + unseen category rate monitoring.
- **Schema Violations:** Immediate alert on rising `422` validation error rates indicating upstream data pipeline changes.

#### Retraining & Promotion Loop
- Drift alerts trigger an **automated or operator-confirmed retraining workflow** on the latest validated S3 dataset snapshot.
- The newly trained `Candidate` model is benchmarked head-to-head against the current `Production` model on a shared recent holdout set.
- **No blind auto-overwrite:** A challenger replaces `@production` only if it passes all quality gates and outperforms (or restores degraded performance over) the incumbent. Otherwise, the current stable version remains active or is restored via rollback.
