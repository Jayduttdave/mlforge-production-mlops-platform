/**
 * Reusable UI component library for MLForge Control Center (XSS-safe DOM builders).
 */

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val === null || val === undefined || val === false) continue;
    if (key === "className") {
      node.className = val;
    } else if (key === "text") {
      node.textContent = String(val);
    } else if (key.startsWith("on") && typeof val === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), val);
    } else if (val === true) {
      node.setAttribute(key, "");
    } else {
      node.setAttribute(key, String(val));
    }
  }
  const items = Array.isArray(children) ? children : [children];
  for (const child of items) {
    if (child === null || child === undefined || child === false) continue;
    node.appendChild(
      child instanceof Node ? child : document.createTextNode(String(child))
    );
  }
  return node;
}

const STATUS_STYLE_MAP = {
  HEALTHY: "status-ok",
  READY: "status-ok",
  LIVE: "status-ok",
  PASS: "status-ok",
  NORMAL: "status-ok",
  "LOW RISK": "status-ok",
  CONFIGURED: "status-info",
  DEGRADED: "status-warn",
  MODERATE: "status-warn",
  "INSUFFICIENT DATA": "status-warn",
  "BASELINE UNAVAILABLE": "status-warn",
  UNAVAILABLE: "status-bad",
  SIGNIFICANT: "status-bad",
  "HIGH RISK": "status-bad",
  FAIL: "status-bad",
  "NOT CONFIGURED": "status-neutral",
  "UNASSIGNED": "status-neutral",
};

export function StatusBadge(status, label = null) {
  const normalized = String(status || "UNKNOWN").toUpperCase();
  const cls = STATUS_STYLE_MAP[normalized] || "status-neutral";
  return el("span", {
    className: `status-badge ${cls}`,
    text: label || normalized,
  });
}

export function MetricCard({ title, value, subtitle = "", badge = null, mono = false }) {
  return el("article", { className: "metric-card" }, [
    el("div", { className: "metric-card-top" }, [
      el("span", { className: "metric-label", text: title }),
      badge,
    ]),
    el("div", {
      className: `metric-value${mono ? " is-mono" : ""}`,
      text: value !== null && value !== undefined ? String(value) : "Unavailable",
    }),
    subtitle ? el("div", { className: "metric-sub", text: subtitle }) : null,
  ]);
}

export function LoadingState(label = "Loading telemetry...") {
  return el("div", { className: "state-box", role: "status" }, [
    el("div", { className: "mono", text: label }),
  ]);
}

export function ErrorState({ title, message, code = null, requestId = null, onRetry = null }) {
  return el("div", { className: "error-box", role: "alert" }, [
    el("div", { className: "error-box-title", text: title || "Operation Failed" }),
    el("div", { text: message }),
    code || requestId
      ? el("div", {
          className: "sidebar-meta",
          text: `${code ? `Code: ${code}` : ""}${code && requestId ? " | " : ""}${
            requestId ? `Request ID: ${requestId}` : ""
          }`,
        })
      : null,
    onRetry
      ? el("div", { className: "form-actions" }, [
          el("button", { className: "ghost-btn", type: "button", text: "Retry", onClick: onRetry }),
        ])
      : null,
  ]);
}

export function ModelCard({ modelInfo, context }) {
  const serving = context?.serving || {};
  const registry = context?.registry || {};
  const aliases = registry?.aliases || {};
  const baseline = context?.baseline || {};
  const finalMetrics = context?.evaluation?.final_metrics?.metrics || null;
  const candidates = context?.evaluation?.model_comparison?.candidates_cv || [];
  const selectedCandidate = candidates.find((c) => c.key === "logistic_regression") || null;

  const kvItems = [
    ["Model Name", modelInfo?.model_name || serving.model_name || "Unavailable"],
    ["Active Alias", `@${modelInfo?.alias || serving.model_alias || "unknown"}`],
    ["Resolved Version", modelInfo?.version ? `v${modelInfo.version}` : "Unavailable"],
    ["Run ID", modelInfo?.run_id || "Unavailable"],
    ["Model Type", modelInfo?.model_type || "Unavailable"],
    ["Dataset SHA-256", modelInfo?.dataset_sha256 || baseline.dataset_sha256 || "Unavailable"],
    [
      "Feature Signature",
      modelInfo?.signature_inputs
        ? `${modelInfo.signature_inputs.length} predictive features validated`
        : "Unavailable",
    ],
    [
      "Preprocessing Pipeline",
      "ChurnDataCleaner + ColumnTransformer (median impute, scaler, OneHotEncoder)",
    ],
  ];

  const aliasChips = ["candidate", "approved", "production"].map((aliasName) => {
    const ver = aliases[aliasName];
    const isActive = modelInfo?.alias === aliasName;
    const badge = ver
      ? StatusBadge(isActive ? "READY" : "CONFIGURED", `@${aliasName} -> v${ver}`)
      : StatusBadge("NOT CONFIGURED", `@${aliasName}: unassigned`);
    return badge;
  });

  const metricRow = el("div", { className: "card-grid-4 section-block" }, [
    MetricCard({
      title: "CV PR-AUC",
      value: selectedCandidate ? selectedCandidate.pr_auc_mean.toFixed(4) : "Unavailable",
      subtitle: selectedCandidate ? `± ${selectedCandidate.pr_auc_std.toFixed(4)} (5-fold CV)` : "",
      mono: true,
    }),
    MetricCard({
      title: "Test PR-AUC",
      value: finalMetrics ? finalMetrics.pr_auc.toFixed(4) : "Unavailable",
      subtitle: "Untouched holdout (1,409 rows)",
      mono: true,
    }),
    MetricCard({
      title: "Test Recall",
      value: finalMetrics ? finalMetrics.recall.toFixed(4) : "Unavailable",
      subtitle: "Min recall floor >= 0.50",
      mono: true,
    }),
    MetricCard({
      title: "Test ROC-AUC",
      value: finalMetrics ? finalMetrics.roc_auc.toFixed(4) : "Unavailable",
      subtitle: finalMetrics ? `F1 ${finalMetrics.f1.toFixed(4)} | Acc ${finalMetrics.accuracy.toFixed(4)}` : "",
      mono: true,
    }),
  ]);

  const featureChips = el(
    "div",
    { className: "chip-list" },
    (modelInfo?.signature_inputs || []).map((name) => el("span", { className: "chip", text: name }))
  );

  return el("div", {}, [
    el("div", { className: "panel" }, [
      el("div", { className: "metric-card-top" }, [
        el("h2", { className: "section-title", text: "MLflow Model Registry & Artifact Contract" }),
        StatusBadge(registry.reachable ? "READY" : "UNAVAILABLE", registry.reachable ? "Registry Reachable" : "Registry Unavailable"),
      ]),
      el("div", { className: "preset-bar" }, [
        el("span", { className: "metric-label", text: "Registry Aliases:" }),
        ...aliasChips,
      ]),
      el(
        "div",
        { className: "kv-grid" },
        kvItems.map(([k, v]) =>
          el("div", { className: "kv-item" }, [
            el("span", { className: "kv-key", text: k }),
            el("span", { className: "kv-val mono", text: v }),
          ])
        )
      ),
      el("div", { className: "section-block" }, [
        el("div", { className: "kv-key", text: "Validated Signature Inputs (No customerID / Churn)" }),
        el("div", { style: "margin-top:8px" }, [featureChips]),
      ]),
    ]),
    metricRow,
  ]);
}

export const CHURN_PRESETS = {
  highRisk: {
    label: "High-Risk Fiber / Month-to-Month",
    values: {
      tenure: 12,
      MonthlyCharges: 70.35,
      TotalCharges: 844.2,
      gender: "Female",
      SeniorCitizen: 0,
      Partner: "No",
      Dependents: "No",
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "Fiber optic",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "Yes",
      StreamingMovies: "No",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
    },
  },
  lowRisk: {
    label: "Low-Risk Two-Year / Auto-Pay",
    values: {
      tenure: 64,
      MonthlyCharges: 54.2,
      TotalCharges: 3468.8,
      gender: "Male",
      SeniorCitizen: 0,
      Partner: "Yes",
      Dependents: "Yes",
      PhoneService: "Yes",
      MultipleLines: "Yes",
      InternetService: "DSL",
      OnlineSecurity: "Yes",
      OnlineBackup: "Yes",
      DeviceProtection: "Yes",
      TechSupport: "Yes",
      StreamingTV: "No",
      StreamingMovies: "No",
      Contract: "Two year",
      PaperlessBilling: "No",
      PaymentMethod: "Credit card (automatic)",
    },
  },
  newCustomer: {
    label: "Tenure=0 Blank TotalCharges",
    values: {
      tenure: 0,
      MonthlyCharges: 39.65,
      TotalCharges: " ",
      gender: "Female",
      SeniorCitizen: 0,
      Partner: "Yes",
      Dependents: "No",
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "DSL",
      OnlineSecurity: "Yes",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "No",
      StreamingMovies: "No",
      Contract: "One year",
      PaperlessBilling: "Yes",
      PaymentMethod: "Bank transfer (automatic)",
    },
  },
};

const FIELD_GROUPS = [
  {
    legend: "Account & Billing (Numerical)",
    fields: [
      { name: "tenure", label: "tenure (months, 0–1200)", type: "number", step: "1", min: 0, max: 1200 },
      { name: "MonthlyCharges", label: "MonthlyCharges (> 0)", type: "number", step: "0.01", min: 0.01, max: 100000 },
      { name: "TotalCharges", label: "TotalCharges (numeric or blank)", type: "text" },
      { name: "Contract", label: "Contract", type: "select", options: ["Month-to-month", "One year", "Two year"] },
      { name: "PaperlessBilling", label: "PaperlessBilling", type: "select", options: ["Yes", "No"] },
      {
        name: "PaymentMethod",
        label: "PaymentMethod",
        type: "select",
        options: [
          "Electronic check",
          "Mailed check",
          "Bank transfer (automatic)",
          "Credit card (automatic)",
        ],
      },
    ],
  },
  {
    legend: "Customer Demographics",
    fields: [
      { name: "gender", label: "gender", type: "select", options: ["Female", "Male"] },
      { name: "SeniorCitizen", label: "SeniorCitizen (0 or 1)", type: "select", options: ["0", "1"] },
      { name: "Partner", label: "Partner", type: "select", options: ["Yes", "No"] },
      { name: "Dependents", label: "Dependents", type: "select", options: ["Yes", "No"] },
    ],
  },
  {
    legend: "Telecom & Internet Services",
    fields: [
      { name: "PhoneService", label: "PhoneService", type: "select", options: ["Yes", "No"] },
      { name: "MultipleLines", label: "MultipleLines", type: "select", options: ["No", "Yes", "No phone service"] },
      { name: "InternetService", label: "InternetService", type: "select", options: ["Fiber optic", "DSL", "No"] },
      { name: "OnlineSecurity", label: "OnlineSecurity", type: "select", options: ["No", "Yes", "No internet service"] },
      { name: "OnlineBackup", label: "OnlineBackup", type: "select", options: ["No", "Yes", "No internet service"] },
      { name: "DeviceProtection", label: "DeviceProtection", type: "select", options: ["No", "Yes", "No internet service"] },
      { name: "TechSupport", label: "TechSupport", type: "select", options: ["No", "Yes", "No internet service"] },
      { name: "StreamingTV", label: "StreamingTV", type: "select", options: ["No", "Yes", "No internet service"] },
      { name: "StreamingMovies", label: "StreamingMovies", type: "select", options: ["No", "Yes", "No internet service"] },
    ],
  },
];

export function PredictionForm({ onSubmitSingle, onSubmitBatch, maxBatchSize = 100 }) {
  let activeTab = "single";
  const wrapper = el("div", { className: "panel" });
  const inputs = {};

  const singleBtn = el("button", { className: "tab-btn is-active", type: "button", text: "Single Customer Prediction" });
  const batchBtn = el("button", { className: "tab-btn", type: "button", text: `Batch Prediction (max ${maxBatchSize})` });
  const tabBar = el("div", { className: "tab-bar" }, [singleBtn, batchBtn]);

  const singleContainer = el("form", { novalidate: true });
  const batchContainer = el("form", { hidden: true, novalidate: true });

  function applyPreset(presetKey) {
    const preset = CHURN_PRESETS[presetKey];
    if (!preset) return;
    for (const [k, v] of Object.entries(preset.values)) {
      if (inputs[k]) inputs[k].value = String(v);
    }
  }

  const presetButtons = Object.entries(CHURN_PRESETS).map(([key, cfg]) =>
    el("button", {
      className: "ghost-btn",
      type: "button",
      text: cfg.label,
      onClick: () => applyPreset(key),
    })
  );
  singleContainer.appendChild(
    el("div", { className: "preset-bar" }, [
      el("span", { className: "metric-label", text: "Presets:" }),
      ...presetButtons,
    ])
  );

  for (const group of FIELD_GROUPS) {
    const grid = el("div", { className: "form-grid-3" });
    for (const field of group.fields) {
      const id = `field-${field.name}`;
      let inputEl;
      if (field.type === "select") {
        inputEl = el(
          "select",
          { id, name: field.name, className: "select-input" },
          field.options.map((opt) => el("option", { value: opt, text: opt }))
        );
      } else {
        inputEl = el("input", {
          id,
          name: field.name,
          type: field.type,
          step: field.step,
          min: field.min,
          max: field.max,
          className: "text-input",
        });
      }
      inputs[field.name] = inputEl;
      grid.appendChild(
        el("div", { className: "field-group" }, [
          el("label", { className: "field-label", for: id, text: field.label }),
          inputEl,
        ])
      );
    }
    singleContainer.appendChild(
      el("fieldset", { className: "form-fieldset" }, [
        el("legend", { text: group.legend }),
        grid,
      ])
    );
  }
  applyPreset("highRisk");

  const singleSubmitBtn = el("button", {
    className: "primary-btn",
    type: "submit",
    text: "Run Churn Prediction (/api/v1/predict)",
  });
  singleContainer.appendChild(el("div", { className: "form-actions" }, [singleSubmitBtn]));

  singleContainer.addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      tenure: Number(inputs.tenure.value),
      MonthlyCharges: Number(inputs.MonthlyCharges.value),
      TotalCharges:
        inputs.TotalCharges.value.trim() === ""
          ? inputs.TotalCharges.value
          : Number.isNaN(Number(inputs.TotalCharges.value))
            ? inputs.TotalCharges.value
            : Number(inputs.TotalCharges.value),
      gender: inputs.gender.value,
      SeniorCitizen: Number(inputs.SeniorCitizen.value),
      Partner: inputs.Partner.value,
      Dependents: inputs.Dependents.value,
      PhoneService: inputs.PhoneService.value,
      MultipleLines: inputs.MultipleLines.value,
      InternetService: inputs.InternetService.value,
      OnlineSecurity: inputs.OnlineSecurity.value,
      OnlineBackup: inputs.OnlineBackup.value,
      DeviceProtection: inputs.DeviceProtection.value,
      TechSupport: inputs.TechSupport.value,
      StreamingTV: inputs.StreamingTV.value,
      StreamingMovies: inputs.StreamingMovies.value,
      Contract: inputs.Contract.value,
      PaperlessBilling: inputs.PaperlessBilling.value,
      PaymentMethod: inputs.PaymentMethod.value,
    };
    singleSubmitBtn.disabled = true;
    singleSubmitBtn.textContent = "Scoring...";
    try {
      await onSubmitSingle(payload);
    } finally {
      singleSubmitBtn.disabled = false;
      singleSubmitBtn.textContent = "Run Churn Prediction (/api/v1/predict)";
    }
  });

  // Batch Tab UI
  const defaultBatch = [CHURN_PRESETS.highRisk.values, CHURN_PRESETS.lowRisk.values, CHURN_PRESETS.newCustomer.values];
  const batchTextarea = el("textarea", {
    id: "batch-json-input",
    className: "textarea-input",
  });
  batchTextarea.value = JSON.stringify(defaultBatch, null, 2);

  const loadSampleBatch = (count) => {
    const pool = [CHURN_PRESETS.highRisk.values, CHURN_PRESETS.lowRisk.values, CHURN_PRESETS.newCustomer.values];
    const items = [];
    for (let i = 0; i < count; i += 1) {
      items.push(pool[i % pool.length]);
    }
    batchTextarea.value = JSON.stringify(items, null, 2);
  };

  const batchSubmitBtn = el("button", {
    className: "primary-btn",
    type: "submit",
    text: "Run Batch Prediction (/api/v1/predict/batch)",
  });

  batchContainer.appendChild(
    el("div", { className: "preset-bar" }, [
      el("span", { className: "metric-label", text: "Generate Batch:" }),
      el("button", { className: "ghost-btn", type: "button", text: "3 Mixed Records", onClick: () => loadSampleBatch(3) }),
      el("button", { className: "ghost-btn", type: "button", text: "15 Mixed Records", onClick: () => loadSampleBatch(15) }),
      el("button", {
        className: "ghost-btn",
        type: "button",
        text: `35 Mixed (Drift Trigger)`,
        onClick: () => loadSampleBatch(35),
      }),
    ])
  );
  batchContainer.appendChild(
    el("div", { className: "field-group" }, [
      el("label", {
        className: "field-label",
        for: "batch-json-input",
        text: `JSON array of 19-feature objects (max_batch_size = ${maxBatchSize})`,
      }),
      batchTextarea,
    ])
  );
  batchContainer.appendChild(el("div", { className: "form-actions" }, [batchSubmitBtn]));

  batchContainer.addEventListener("submit", async (e) => {
    e.preventDefault();
    batchSubmitBtn.disabled = true;
    batchSubmitBtn.textContent = "Scoring Batch...";
    try {
      await onSubmitBatch(batchTextarea.value);
    } finally {
      batchSubmitBtn.disabled = false;
      batchSubmitBtn.textContent = "Run Batch Prediction (/api/v1/predict/batch)";
    }
  });

  function switchTab(next) {
    activeTab = next;
    singleBtn.classList.toggle("is-active", activeTab === "single");
    batchBtn.classList.toggle("is-active", activeTab === "batch");
    singleContainer.hidden = activeTab !== "single";
    batchContainer.hidden = activeTab !== "batch";
  }

  singleBtn.addEventListener("click", () => switchTab("single"));
  batchBtn.addEventListener("click", () => switchTab("batch"));

  wrapper.appendChild(tabBar);
  wrapper.appendChild(singleContainer);
  wrapper.appendChild(batchContainer);
  return wrapper;
}

export function PredictionResult({ resultPayload = null, batchResult = null, emptyLabel = "Submit a customer payload to inspect live MLflow pipeline scoring." }) {
  if (!resultPayload && !batchResult) {
    return el("div", { className: "panel" }, [
      el("h2", { className: "section-title", text: "Customer Churn Risk" }),
      el("div", { className: "state-box", text: emptyLabel }),
    ]);
  }

  if (batchResult) {
    const preds = batchResult.data.predictions || [];
    const total = preds.length;
    const highRiskCount = preds.filter((p) => p.prediction === 1).length;
    const avgProb =
      total > 0 ? preds.reduce((acc, p) => acc + Number(p.probability || 0), 0) / total : 0;

    return el("div", { className: "panel risk-hero" }, [
      el("div", { className: "metric-card-top" }, [
        el("h2", { className: "section-title", text: "Batch Prediction Summary" }),
        StatusBadge("READY", `${total} Scored`),
      ]),
      el("div", { className: "card-grid-2" }, [
        MetricCard({ title: "Submitted Records", value: batchResult.data.count, mono: true }),
        MetricCard({ title: "Successful Predictions", value: total, subtitle: "Failures: 0", mono: true }),
        MetricCard({ title: "Average Probability", value: `${(avgProb * 100).toFixed(1)}%`, mono: true }),
        MetricCard({ title: "High-Risk Count", value: highRiskCount, subtitle: `${total - highRiskCount} Low Risk`, mono: true }),
      ]),
      el("div", { className: "kv-grid" }, [
        el("div", { className: "kv-item" }, [
          el("span", { className: "kv-key", text: "Model" }),
          el("span", {
            className: "kv-val mono",
            text: `${batchResult.data.model.name} v${batchResult.data.model.version} (@${batchResult.data.model.alias})`,
          }),
        ]),
        el("div", { className: "kv-item" }, [
          el("span", { className: "kv-key", text: "Batch Latency / Request ID" }),
          el("span", {
            className: "kv-val mono",
            text: `${batchResult.data.latency_ms} ms | ${batchResult.requestId || "-"}`,
          }),
        ]),
      ]),
      el("div", { className: "data-table-wrap" }, [
        el("table", { className: "data-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "#" }),
              el("th", { text: "Churn Risk" }),
              el("th", { text: "Probability" }),
              el("th", { text: "Label" }),
            ]),
          ]),
          el(
            "tbody",
            {},
            preds.slice(0, 25).map((item, idx) =>
              el("tr", {}, [
                el("td", { className: "mono", text: idx + 1 }),
                el("td", {}, [StatusBadge(item.prediction === 1 ? "HIGH RISK" : "LOW RISK")]),
                el("td", { className: "mono", text: `${(item.probability * 100).toFixed(2)}%` }),
                el("td", { className: "mono", text: item.prediction_label }),
              ])
            )
          ),
        ]),
      ]),
    ]);
  }

  const d = resultPayload.data;
  const pct = (Number(d.probability) * 100).toFixed(1);
  const isHigh = d.prediction === 1;

  return el("div", { className: "panel risk-hero" }, [
    el("div", { className: "metric-card-top" }, [
      el("h2", { className: "section-title", text: "Customer Churn Risk" }),
      StatusBadge(isHigh ? "HIGH RISK" : "LOW RISK"),
    ]),
    el("div", { className: "risk-score-row" }, [
      el("div", { className: "risk-percent", text: `${pct}%` }),
      el("span", {
        className: "mono metric-sub",
        text: `Prediction: ${d.prediction_label} (${d.prediction})`,
      }),
    ]),
    el("div", { className: "risk-track" }, [
      el("div", {
        className: `risk-fill ${isHigh ? "is-high" : "is-low"}`,
        style: `width:${Math.min(Math.max(Number(d.probability) * 100, 0), 100)}%`,
      }),
    ]),
    el("div", { className: "kv-grid" }, [
      el("div", { className: "kv-item" }, [
        el("span", { className: "kv-key", text: "Model" }),
        el("span", {
          className: "kv-val mono",
          text: `${d.model.name} v${d.model.version} (@${d.model.alias})`,
        }),
      ]),
      el("div", { className: "kv-item" }, [
        el("span", { className: "kv-key", text: "Raw Probability" }),
        el("span", { className: "kv-val mono", text: d.probability }),
      ]),
      el("div", { className: "kv-item" }, [
        el("span", { className: "kv-key", text: "Inference Latency" }),
        el("span", { className: "kv-val mono", text: `${d.latency_ms} ms` }),
      ]),
      el("div", { className: "kv-item" }, [
        el("span", { className: "kv-key", text: "Timestamp (UTC)" }),
        el("span", { className: "kv-val mono", text: resultPayload.timestampUtc }),
      ]),
      el("div", { className: "kv-item" }, [
        el("span", { className: "kv-key", text: "Request ID" }),
        el("span", { className: "kv-val mono", text: resultPayload.requestId || "-" }),
      ]),
    ]),
  ]);
}

export function DriftTable({ driftReport }) {
  const statusMap = {
    no_drift: "NORMAL",
    moderate_drift: "MODERATE",
    significant_drift: "SIGNIFICANT",
    insufficient_data: "INSUFFICIENT DATA",
    baseline_unavailable: "BASELINE UNAVAILABLE",
    degraded: "DEGRADED",
  };

  if (!driftReport) {
    return ErrorState({
      title: "Drift Endpoint Unavailable",
      message: "Could not retrieve /api/v1/monitoring/drift.",
    });
  }

  const featureRows = driftReport.feature_drifts || [];
  const thresholds = driftReport.thresholds || {};

  if (featureRows.length === 0) {
    const overallLabel = statusMap[driftReport.status] || driftReport.status.toUpperCase();
    const detail =
      driftReport.status === "insufficient_data"
        ? `Current monitoring window contains ${driftReport.sample_count} sample(s); minimum ${driftReport.min_samples_required} observations are required before computing PSI drift.`
        : driftReport.status === "baseline_unavailable"
          ? "Reference baseline artifact was not found at MLFORGE_MONITORING_BASELINE_PATH. Run `python -m ml_platform.monitoring.baseline`."
          : "Monitoring store is currently degraded; inference remains active.";
    return el("div", { className: "panel" }, [
      el("div", { className: "metric-card-top" }, [
        el("h2", { className: "section-title", text: "Feature PSI Drift Table" }),
        StatusBadge(overallLabel),
      ]),
      el("div", { className: "state-box", text: detail }),
    ]);
  }

  return el("div", { className: "panel" }, [
    el("div", { className: "metric-card-top" }, [
      el("h2", { className: "section-title", text: "Feature-Level PSI Drift Breakdown" }),
      StatusBadge(statusMap[driftReport.status] || "UNKNOWN"),
    ]),
    el("div", { className: "data-table-wrap" }, [
      el("table", { className: "data-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Feature" }),
            el("th", { text: "Type" }),
            el("th", { text: "PSI" }),
            el("th", { text: "Sig. Threshold" }),
            el("th", { text: "Status" }),
          ]),
        ]),
        el(
          "tbody",
          {},
          featureRows.map((row) => {
            const sevLabel = statusMap[row.severity] || "UNKNOWN";
            const thresh =
              row.feature_type === "numerical"
                ? thresholds.numerical_drift_threshold
                : thresholds.categorical_drift_threshold;
            return el("tr", {}, [
              el("td", { className: "mono", text: row.feature_name }),
              el("td", { text: row.feature_type }),
              el("td", { className: "mono", text: Number(row.psi).toFixed(4) }),
              el("td", { className: "mono", text: thresh !== undefined ? Number(thresh).toFixed(2) : "-" }),
              el("td", {}, [StatusBadge(sevLabel)]),
            ]);
          })
        ),
      ]),
    ]),
  ]);
}

export function MonitoringChart({ title, bars = [], emptyMessage = "Insufficient telemetry for historical visualization" }) {
  const total = bars.reduce((sum, b) => sum + Number(b.value || 0), 0);
  const panel = el("div", { className: "panel" }, [
    el("h2", { className: "section-title", text: title }),
  ]);

  if (!bars.length || total <= 0) {
    panel.appendChild(el("div", { className: "state-box", text: emptyMessage }));
    return panel;
  }

  const maxVal = Math.max(...bars.map((b) => Number(b.value || 0)), 1);
  const svgNS = "http://www.w3.org/2000/svg";
  const width = 460;
  const rowH = 30;
  const height = Math.max(bars.length * rowH + 16, 90);
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", title);

  bars.forEach((bar, idx) => {
    const y = 10 + idx * rowH;
    const labelTxt = document.createElementNS(svgNS, "text");
    labelTxt.setAttribute("x", "4");
    labelTxt.setAttribute("y", String(y + 15));
    labelTxt.setAttribute("fill", "currentColor");
    labelTxt.setAttribute("font-size", "11");
    labelTxt.setAttribute("font-family", "ui-monospace, monospace");
    labelTxt.textContent = String(bar.label);
    svg.appendChild(labelTxt);

    const track = document.createElementNS(svgNS, "rect");
    track.setAttribute("x", "130");
    track.setAttribute("y", String(y + 4));
    track.setAttribute("width", "250");
    track.setAttribute("height", "14");
    track.setAttribute("rx", "4");
    track.setAttribute("fill", "rgba(148,163,184,0.14)");
    svg.appendChild(track);

    const barWidth = Math.max(Math.round((Number(bar.value) / maxVal) * 250), bar.value > 0 ? 4 : 0);
    const fillRect = document.createElementNS(svgNS, "rect");
    fillRect.setAttribute("x", "130");
    fillRect.setAttribute("y", String(y + 4));
    fillRect.setAttribute("width", String(barWidth));
    fillRect.setAttribute("height", "14");
    fillRect.setAttribute("rx", "4");
    fillRect.setAttribute("fill", bar.color || "#6366f1");
    svg.appendChild(fillRect);

    const valTxt = document.createElementNS(svgNS, "text");
    valTxt.setAttribute("x", "392");
    valTxt.setAttribute("y", String(y + 15));
    valTxt.setAttribute("fill", "currentColor");
    valTxt.setAttribute("font-size", "11");
    valTxt.setAttribute("font-family", "ui-monospace, monospace");
    valTxt.textContent = String(bar.value);
    svg.appendChild(valTxt);
  });

  panel.appendChild(svg);
  return panel;
}

export function InfrastructureCard({ title, role, status, details = [] }) {
  return el("article", { className: "panel" }, [
    el("div", { className: "metric-card-top" }, [
      el("h3", { className: "section-title", text: title }),
      StatusBadge(status),
    ]),
    el("p", { className: "metric-sub", text: role }),
    details.length
      ? el(
          "ul",
          { className: "security-list" },
          details.map((d) => el("li", {}, [el("span", { className: "chip", text: d })]))
        )
      : null,
  ]);
}

export function SecurityControl({ category, items = [], active = true }) {
  return el("article", { className: "panel" }, [
    el("div", { className: "metric-card-top" }, [
      el("h3", { className: "section-title", text: category }),
      StatusBadge(active ? "PASS" : "NOT CONFIGURED", active ? "ENFORCED" : "OPTIONAL / OFF"),
    ]),
    el(
      "ul",
      { className: "security-list" },
      items.map((item) =>
        el("li", {}, [
          el("span", { className: "check-icon", text: item.enabled === false ? "○" : "✓" }),
          el("span", { text: item.label }),
        ])
      )
    ),
  ]);
}

export function PipelineStep({ index, title, subtitle, status = "PASS" }) {
  return el("div", { className: "pipeline-step" }, [
    el("div", { className: "metric-card-top" }, [
      el("span", { className: "pipeline-step-index", text: `STAGE ${String(index).padStart(2, "0")}` }),
      StatusBadge(status),
    ]),
    el("div", { className: "pipeline-step-title", text: title }),
    el("div", { className: "metric-sub", text: subtitle }),
  ]);
}

export function ArchitectureDiagram() {
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 980 330");
  svg.setAttribute("class", "arch-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "MLForge End-to-End Platform Architecture");

  function box(x, y, w, h, title, sub, stroke = "#6366f1") {
    const g = document.createElementNS(svgNS, "g");
    const r = document.createElementNS(svgNS, "rect");
    r.setAttribute("x", x);
    r.setAttribute("y", y);
    r.setAttribute("width", w);
    r.setAttribute("height", h);
    r.setAttribute("rx", "8");
    r.setAttribute("fill", "rgba(22,31,48,0.88)");
    r.setAttribute("stroke", stroke);
    r.setAttribute("stroke-width", "1.4");
    g.appendChild(r);

    const t1 = document.createElementNS(svgNS, "text");
    t1.setAttribute("x", x + w / 2);
    t1.setAttribute("y", y + 25);
    t1.setAttribute("text-anchor", "middle");
    t1.setAttribute("fill", "#f1f5f9");
    t1.setAttribute("font-size", "12");
    t1.setAttribute("font-weight", "600");
    t1.textContent = title;
    g.appendChild(t1);

    const t2 = document.createElementNS(svgNS, "text");
    t2.setAttribute("x", x + w / 2);
    t2.setAttribute("y", y + 43);
    t2.setAttribute("text-anchor", "middle");
    t2.setAttribute("fill", "#94a3b8");
    t2.setAttribute("font-size", "10");
    t2.setAttribute("font-family", "ui-monospace, monospace");
    t2.textContent = sub;
    g.appendChild(t2);
    svg.appendChild(g);
  }

  function arrow(x1, y1, x2, y2) {
    const line = document.createElementNS(svgNS, "line");
    line.setAttribute("x1", x1);
    line.setAttribute("y1", y1);
    line.setAttribute("x2", x2);
    line.setAttribute("y2", y2);
    line.setAttribute("stroke", "#64748b");
    line.setAttribute("stroke-width", "1.6");
    svg.appendChild(line);
  }

  // Row 1: Offline -> Registry -> Serving -> Docker -> AWS
  const row1 = [
    [16, "Telco Dataset", "7,043 rows", "#38bdf8"],
    [136, "Validation", "Schema + Quality", "#38bdf8"],
    [256, "Feature Pipe", "ChurnDataCleaner", "#6366f1"],
    [376, "Model Train", "5-Fold CV", "#6366f1"],
    [496, "MLflow Track", "MLForge-Churn", "#6366f1"],
    [616, "Model Registry", "@approved v2", "#10b981"],
    [736, "FastAPI API", "Port 8000", "#10b981"],
    [856, "Docker -> AWS", "ECR / EC2 / SSM", "#f59e0b"],
  ];
  row1.forEach(([x, t, s, c], i) => {
    box(x, 28, 108, 58, t, s, c);
    if (i < row1.length - 1) arrow(x + 108, 57, x + 120, 57);
  });

  // Row 2: Storage (S3) + Monitoring Path
  box(16, 195, 220, 62, "Amazon S3", "datasets/ & mlflow-artifacts/", "#f59e0b");
  arrow(70, 86, 70, 195);
  arrow(550, 86, 175, 195);

  box(340, 195, 175, 62, "Bounded SQLite", "5,000 rows + PSI Drift", "#38bdf8");
  box(540, 195, 175, 62, "Prometheus", "/metrics + alerts.yml", "#38bdf8");
  box(740, 195, 220, 62, "Grafana (:3000)", "11-Panel Dashboard & CW", "#10b981");

  arrow(790, 86, 428, 195);
  arrow(790, 86, 628, 195);
  arrow(715, 226, 740, 226);

  return el("div", { className: "panel diagram-wrap" }, [svg]);
}
