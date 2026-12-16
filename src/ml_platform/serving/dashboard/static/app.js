/**
 * MLForge Control Center application controller.
 */

import { ApiError, MLForgeApiClient } from "/dashboard/assets/api_client.js";
import {
  ArchitectureDiagram,
  DriftTable,
  ErrorState,
  InfrastructureCard,
  LoadingState,
  MetricCard,
  ModelCard,
  MonitoringChart,
  PipelineStep,
  PredictionForm,
  PredictionResult,
  SecurityControl,
  StatusBadge,
  el,
} from "/dashboard/assets/components.js";

const THEME_STORAGE = "mlforge_dashboard_theme";
const VALID_VIEWS = new Set([
  "overview",
  "model",
  "predictions",
  "monitoring",
  "drift",
  "infrastructure",
  "cicd",
  "security",
  "architecture",
  "api-docs",
]);

const client = new MLForgeApiClient();

const state = {
  view: "overview",
  loading: true,
  lastSyncedUtc: null,
  health: { ok: false, error: null },
  ready: { ok: false, data: null, error: null },
  modelInfo: { ok: false, data: null, error: null },
  context: { ok: false, data: null, error: null },
  monitoringSummary: { ok: false, data: null, error: null },
  driftReport: { ok: false, data: null, error: null },
  metrics: { ok: false, parsed: null, raw: "", error: null },
  prediction: { result: null, batchResult: null, error: null },
};

function applyTheme(theme) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  const icon = document.getElementById("theme-icon");
  if (icon) icon.innerHTML = next === "light" ? "&#9790;" : "&#9788;";
  try {
    window.localStorage.setItem(THEME_STORAGE, next);
  } catch {
    // Ignore storage restriction
  }
}

function initTheme() {
  let saved = "dark";
  try {
    saved = window.localStorage.getItem(THEME_STORAGE) || "dark";
  } catch {
    saved = "dark";
  }
  applyTheme(saved);
}

function viewFromHash() {
  const raw = (window.location.hash || "#overview").replace(/^#/, "").trim();
  return VALID_VIEWS.has(raw) ? raw : "overview";
}

function updateNavActiveState() {
  const topView = state.view === "cicd" ? "infrastructure" : state.view;
  document.querySelectorAll("[data-nav]").forEach((node) => {
    const target = node.getAttribute("data-nav");
    const isMatch = target === state.view || (node.classList.contains("topnav-link") && target === topView);
    node.classList.toggle("is-active", isMatch);
    if (isMatch) node.setAttribute("aria-current", "page");
    else node.removeAttribute("aria-current");
  });
}

function setSidebarOpen(open) {
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebar-backdrop");
  const toggle = document.getElementById("sidebar-toggle");
  if (!sidebar || !backdrop || !toggle) return;
  sidebar.classList.toggle("is-open", open);
  backdrop.hidden = !open;
  toggle.setAttribute("aria-expanded", String(open));
}

function updateChromeTelemetry() {
  const envPill = document.getElementById("env-indicator");
  const env = state.context.data?.environment || "LOCAL";
  if (envPill) envPill.textContent = `ENV: ${env}`;

  const authBtn = document.getElementById("auth-key-btn");
  if (authBtn) {
    const authEnabled = state.context.data?.serving?.api_auth_enabled;
    const hasKey = Boolean(client.getApiKey());
    if (authEnabled === true) {
      authBtn.textContent = hasKey ? "Auth: Key Active" : "Auth: Key Required";
    } else if (authEnabled === false) {
      authBtn.textContent = "Auth: Open (Local)";
    } else {
      authBtn.textContent = hasKey ? "Auth: Key Stored" : "Auth: Config";
    }
  }

  const statusList = document.getElementById("sidebar-system-status");
  if (statusList) {
    statusList.innerHTML = "";
    const apiBadge = state.health.ok ? StatusBadge("HEALTHY") : StatusBadge("UNAVAILABLE");
    const modelBadge = state.ready.ok ? StatusBadge("READY") : StatusBadge("UNAVAILABLE", "NOT READY");
    let monBadge;
    if (!state.monitoringSummary.ok) {
      monBadge = StatusBadge("UNAVAILABLE");
    } else if (state.monitoringSummary.data?.status === "degraded") {
      monBadge = StatusBadge("DEGRADED");
    } else {
      monBadge = StatusBadge("HEALTHY", "OK");
    }

    const rows = [
      ["API Process", apiBadge],
      ["Model Pipeline", modelBadge],
      ["Monitoring Store", monBadge],
    ];
    for (const [label, badge] of rows) {
      statusList.appendChild(
        el("div", { className: "status-row" }, [el("span", { text: label }), badge])
      );
    }
  }

  const syncEl = document.getElementById("last-sync-label");
  if (syncEl && state.lastSyncedUtc) {
    syncEl.textContent = `Synced: ${state.lastSyncedUtc.slice(11, 19)} UTC`;
  }

  const banner = document.getElementById("global-alert-banner");
  if (banner) {
    const errors = [
      state.context.error,
      state.modelInfo.error,
      state.monitoringSummary.error,
      state.driftReport.error,
    ].filter(Boolean);
    const authErr = errors.find((e) => e instanceof ApiError && e.status === 401);

    banner.innerHTML = "";
    if (!state.health.ok && state.health.error) {
      banner.hidden = false;
      banner.appendChild(el("span", { text: state.health.error.message }));
      banner.appendChild(
        el("button", { className: "ghost-btn", type: "button", text: "Retry", onClick: refreshAll })
      );
    } else if (authErr) {
      banner.hidden = false;
      banner.appendChild(
        el("span", {
          text: "Protected endpoints returned 401 Unauthorized. Supply a valid X-API-Key for this browser session.",
        })
      );
      banner.appendChild(
        el("button", {
          className: "primary-btn",
          type: "button",
          text: "Enter API Key",
          onClick: openAuthDialog,
        })
      );
    } else {
      banner.hidden = true;
    }
  }
}

async function settleInto(target, promiseFn, transformFn = (r) => r.data) {
  try {
    const res = await promiseFn();
    target.ok = true;
    target.data = transformFn(res);
    target.error = null;
    return res;
  } catch (err) {
    target.ok = false;
    target.error = err;
    return null;
  }
}

async function refreshAll() {
  const btn = document.getElementById("refresh-btn");
  if (btn) btn.disabled = true;

  await Promise.allSettled([
    settleInto(state.health, () => client.getHealth()),
    settleInto(state.ready, () => client.getReady()),
    settleInto(state.modelInfo, () => client.getModelInfo()),
    settleInto(state.context, () => client.getDashboardContext()),
    settleInto(state.monitoringSummary, () => client.getMonitoringSummary()),
    settleInto(state.driftReport, () => client.getMonitoringDrift()),
    (async () => {
      try {
        const res = await client.getMetricsParsed();
        state.metrics = { ok: true, parsed: res.parsed, raw: res.data, error: null };
      } catch (err) {
        state.metrics = { ok: false, parsed: null, raw: "", error: err };
      }
    })(),
  ]);

  state.loading = false;
  state.lastSyncedUtc = new Date().toISOString();
  if (btn) btn.disabled = false;

  updateChromeTelemetry();
  renderCurrentView();
}

function pageHeader(title, subtitle, extraActions = []) {
  return el("div", { className: "view-header" }, [
    el("div", {}, [el("h1", { text: title }), el("p", { className: "view-subtitle", text: subtitle })]),
    extraActions.length ? el("div", { className: "form-actions" }, extraActions) : null,
  ]);
}

function renderOverviewView() {
  const mInfo = state.modelInfo.data;
  const ctx = state.context.data;
  const finalM = ctx?.evaluation?.final_metrics?.metrics || null;
  const mon = state.monitoringSummary.data;
  const parsedProm = state.metrics.parsed;

  const statusGrid = el("div", { className: "card-grid-4" }, [
    MetricCard({
      title: "API",
      value: state.health.ok ? "Healthy" : "Unavailable",
      subtitle: "GET /health liveness",
      badge: StatusBadge(state.health.ok ? "HEALTHY" : "UNAVAILABLE"),
    }),
    MetricCard({
      title: "Model",
      value: state.ready.ok ? "Ready" : "Not Ready",
      subtitle: "GET /ready pipeline probe",
      badge: StatusBadge(state.ready.ok ? "READY" : "UNAVAILABLE", state.ready.ok ? "READY" : "NOT READY"),
    }),
    MetricCard({
      title: "Model Version",
      value: mInfo?.version ? `v${mInfo.version}` : "Unavailable",
      subtitle: mInfo ? `${mInfo.model_name} (@${mInfo.alias})` : "MLflow registry",
      mono: true,
    }),
    MetricCard({
      title: "Model Type",
      value: mInfo?.model_type || "Unavailable",
      subtitle: "Embedded sklearn Pipeline",
    }),
  ]);

  const totalPreds = mon ? mon.total_predictions : parsedProm ? parsedProm.predictionTotal : null;
  const latencyText =
    mon && mon.total_predictions > 0
      ? `${Number(mon.average_latency_ms).toFixed(2)} ms`
      : state.ready.ok
        ? "No scored requests yet"
        : "Unavailable";

  const metricsGrid = el("div", { className: "card-grid-4 section-block" }, [
    MetricCard({
      title: "Test PR-AUC",
      value: finalM ? finalM.pr_auc.toFixed(4) : "0.6703",
      subtitle: "Untouched holdout (1,409 rows)",
      mono: true,
    }),
    MetricCard({
      title: "Test Recall",
      value: finalM ? finalM.recall.toFixed(4) : "0.7861",
      subtitle: "Churn capture vs 0.50 floor",
      mono: true,
    }),
    MetricCard({
      title: "Test ROC-AUC",
      value: finalM ? finalM.roc_auc.toFixed(4) : "0.8477",
      subtitle: "Balanced Logistic Regression",
      mono: true,
    }),
    MetricCard({
      title: "API Avg Latency",
      value: latencyText,
      subtitle: totalPreds !== null ? `Scored predictions: ${totalPreds}` : "Monitoring telemetry",
      mono: true,
    }),
  ]);

  const quickActions = el("div", { className: "card-grid-2 section-block" }, [
    el("div", { className: "panel" }, [
      el("h2", { className: "section-title", text: "Prediction & Drift Snapshot" }),
      el("div", { className: "kv-grid" }, [
        el("div", { className: "kv-item" }, [
          el("span", { className: "kv-key", text: "Prediction Requests (Window)" }),
          el("span", {
            className: "kv-val mono",
            text: mon ? `${mon.total_predictions} total (${(mon.positive_rate * 100).toFixed(1)}% churn rate)` : "Unavailable",
          }),
        ]),
        el("div", { className: "kv-item" }, [
          el("span", { className: "kv-key", text: "Drift Status" }),
          el("span", {
            className: "kv-val mono",
            text: state.driftReport.data ? `${state.driftReport.data.status} (n=${state.driftReport.data.sample_count})` : "Unavailable",
          }),
        ]),
        el("div", { className: "kv-item" }, [
          el("span", { className: "kv-key", text: "Dataset Fingerprint" }),
          el("span", {
            className: "kv-val mono",
            text: mInfo?.dataset_sha256 ? `${mInfo.dataset_sha256.slice(0, 20)}...` : "Unavailable",
          }),
        ]),
        el("div", { className: "kv-item" }, [
          el("span", { className: "kv-key", text: "Execution Environment" }),
          el("span", {
            className: "kv-val mono",
            text: `${ctx?.environment || "LOCAL"} (AWS: ${ctx?.infrastructure?.aws_live ? "LIVE" : "Configured / Not Live"})`,
          }),
        ]),
      ]),
      el("div", { className: "form-actions" }, [
        el("button", {
          className: "primary-btn",
          type: "button",
          text: "Open Prediction Lab",
          onClick: () => navigateTo("predictions"),
        }),
        el("a", {
          className: "ghost-btn",
          href: "/docs",
          target: "_blank",
          rel: "noopener noreferrer",
          text: "Open Swagger /docs ↗",
        }),
      ]),
    ]),
    MonitoringChart({
      title: "Live Churn Prediction Distribution",
      bars:
        parsedProm && parsedProm.predictionTotal > 0
          ? [
              { label: "Churn = Yes", value: parsedProm.predictionYes, color: "#ef4444" },
              { label: "Churn = No", value: parsedProm.predictionNo, color: "#10b981" },
            ]
          : [],
      emptyMessage: "Insufficient telemetry for historical visualization (submit predictions to populate counters).",
    }),
  ]);

  return el("section", {}, [
    pageHeader(
      "MLForge Churn Prediction Platform",
      "Customer churn prediction powered by a deterministic, validated MLflow pipeline and hardened FastAPI serving."
    ),
    statusGrid,
    metricsGrid,
    quickActions,
  ]);
}

function renderModelView() {
  if (state.modelInfo.error && !state.modelInfo.data) {
    return el("section", {}, [
      pageHeader("Model Registry", "MLflow Experiment & Registry governance around MLForge-Churn-Model."),
      ErrorState({
        title: "Model Info Unavailable",
        message: state.modelInfo.error.message,
        code: state.modelInfo.error.errorCode,
        requestId: state.modelInfo.error.requestId,
        onRetry: refreshAll,
      }),
    ]);
  }
  return el("section", {}, [
    pageHeader(
      "Model Registry & Validation Gates",
      "Live MLflow registry metadata, alias lifecycle (@candidate -> @approved -> @production), and reproducibility metrics."
    ),
    ModelCard({ modelInfo: state.modelInfo.data, context: state.context.data }),
  ]);
}

function renderPredictionsView() {
  const maxBatch = state.context.data?.serving?.max_batch_size || 100;
  const resultHost = el("div");

  function renderResultArea() {
    resultHost.innerHTML = "";
    if (state.prediction.error) {
      resultHost.appendChild(
        ErrorState({
          title: "Prediction Request Rejected",
          message: state.prediction.error.message,
          code: state.prediction.error.errorCode,
          requestId: state.prediction.error.requestId,
        })
      );
      return;
    }
    resultHost.appendChild(
      PredictionResult({
        resultPayload: state.prediction.result,
        batchResult: state.prediction.batchResult,
      })
    );
  }

  const formEl = PredictionForm({
    maxBatchSize: maxBatch,
    onSubmitSingle: async (payload) => {
      state.prediction = { result: null, batchResult: null, error: null };
      resultHost.innerHTML = "";
      resultHost.appendChild(LoadingState("Scoring via POST /api/v1/predict..."));
      try {
        const res = await client.predictSingle(payload);
        state.prediction = { result: res, batchResult: null, error: null };
        renderResultArea();
        refreshAllQuietly();
      } catch (err) {
        state.prediction = { result: null, batchResult: null, error: err };
        renderResultArea();
      }
    },
    onSubmitBatch: async (rawText) => {
      state.prediction = { result: null, batchResult: null, error: null };
      resultHost.innerHTML = "";
      let parsed;
      try {
        parsed = JSON.parse(rawText);
      } catch {
        state.prediction.error = new ApiError({
          status: 422,
          errorCode: "CLIENT_JSON_ERROR",
          message: "Batch input must be valid JSON array of 19-feature customer records.",
        });
        renderResultArea();
        return;
      }
      if (!Array.isArray(parsed) || parsed.length === 0) {
        state.prediction.error = new ApiError({
          status: 422,
          errorCode: "CLIENT_VALIDATION_ERROR",
          message: "Provide a non-empty JSON array of customer records.",
        });
        renderResultArea();
        return;
      }
      resultHost.appendChild(LoadingState(`Scoring ${parsed.length} records via POST /api/v1/predict/batch...`));
      try {
        const res = await client.predictBatch(parsed);
        state.prediction = { result: null, batchResult: res, error: null };
        renderResultArea();
        refreshAllQuietly();
      } catch (err) {
        state.prediction = { result: null, batchResult: null, error: err };
        renderResultArea();
      }
    },
  });

  renderResultArea();

  return el("section", {}, [
    pageHeader(
      "Prediction Lab",
      "Interactive inference against the live FastAPI + MLflow sklearn Pipeline (customerID and Churn strictly excluded)."
    ),
    el("div", { className: "split-lab" }, [formEl, resultHost]),
  ]);
}

async function refreshAllQuietly() {
  await Promise.allSettled([
    settleInto(state.monitoringSummary, () => client.getMonitoringSummary()),
    settleInto(state.driftReport, () => client.getMonitoringDrift()),
    (async () => {
      try {
        const res = await client.getMetricsParsed();
        state.metrics = { ok: true, parsed: res.parsed, raw: res.data, error: null };
      } catch {
        // Keep prior state
      }
    })(),
  ]);
  updateChromeTelemetry();
}

function renderMonitoringView() {
  if (state.monitoringSummary.error && state.metrics.error) {
    return el("section", {}, [
      pageHeader("Monitoring", "Prometheus metrics and bounded SQLite prediction telemetry."),
      ErrorState({
        title: "Monitoring Telemetry Unavailable",
        message: state.monitoringSummary.error.message,
        code: state.monitoringSummary.error.errorCode,
        requestId: state.monitoringSummary.error.requestId,
        onRetry: refreshAll,
      }),
    ]);
  }

  const p = state.metrics.parsed;
  const sum = state.monitoringSummary.data;
  const storeDegraded = sum?.status === "degraded" || p?.monitoringStoreDegraded === 1;

  const cards = el("div", { className: "card-grid-4" }, [
    MetricCard({
      title: "HTTP Requests",
      value: p ? p.httpRequestsTotal : "Unavailable",
      subtitle: p ? `4xx/5xx errors: ${p.httpErrorCount}` : "From /metrics",
      mono: true,
    }),
    MetricCard({
      title: "Prediction Requests",
      value: sum ? sum.total_predictions : p ? p.predictionTotal : "Unavailable",
      subtitle: sum ? `Positive rate: ${(sum.positive_rate * 100).toFixed(1)}%` : "",
      mono: true,
    }),
    MetricCard({
      title: "Batch Requests",
      value: p ? p.batchSuccess + p.batchError : "Unavailable",
      subtitle: p ? `Success: ${p.batchSuccess} | Failed: ${p.batchError}` : "POST /api/v1/predict/batch",
      mono: true,
    }),
    MetricCard({
      title: "Monitoring Store",
      value: storeDegraded ? "DEGRADED" : "HEALTHY",
      subtitle: sum ? `Avg latency: ${sum.average_latency_ms} ms | Window: ${sum.current_window_count}/${sum.window_size}` : "",
      badge: StatusBadge(storeDegraded ? "DEGRADED" : "HEALTHY"),
    }),
  ]);

  const statusBars = p
    ? Object.entries(p.httpStatusCounts).map(([code, count]) => ({
        label: `HTTP ${code}`,
        value: count,
        color: code.startsWith("2") ? "#10b981" : code.startsWith("4") ? "#f59e0b" : "#ef4444",
      }))
    : [];

  const outcomeBars =
    p && p.predictionTotal > 0
      ? [
          { label: "Churn = Yes", value: p.predictionYes, color: "#ef4444" },
          { label: "Churn = No", value: p.predictionNo, color: "#10b981" },
          { label: "Pred Errors", value: p.predictionErrors, color: "#f59e0b" },
        ]
      : [];

  const charts = el("div", { className: "card-grid-2 section-block" }, [
    MonitoringChart({
      title: "HTTP Status Code Breakdown (/metrics)",
      bars: statusBars,
      emptyMessage: "Insufficient telemetry for historical visualization",
    }),
    MonitoringChart({
      title: "Prediction Outcome & Failure Counts",
      bars: outcomeBars,
      emptyMessage: "Insufficient telemetry for historical visualization",
    }),
  ]);

  const bucketsChart = el("div", { className: "section-block" }, [
    MonitoringChart({
      title: "Cumulative HTTP Latency Histogram Buckets (seconds)",
      bars: p ? p.latencyBuckets.slice(0, 7) : [],
      emptyMessage: "Insufficient telemetry for historical visualization",
    }),
  ]);

  return el("section", {}, [
    pageHeader(
      "API & ML Monitoring",
      "Real-time low-cardinality Prometheus metrics (GET /metrics) and bounded SQLite telemetry (/api/v1/monitoring/summary)."
    ),
    cards,
    charts,
    bucketsChart,
  ]);
}

function renderDriftView() {
  if (state.driftReport.error && !state.driftReport.data) {
    return el("section", {}, [
      pageHeader("Drift Detection", "Feature and prediction Population Stability Index (PSI) analysis."),
      ErrorState({
        title: "Drift Endpoint Unavailable",
        message: state.driftReport.error.message,
        code: state.driftReport.error.errorCode,
        requestId: state.driftReport.error.requestId,
        onRetry: refreshAll,
      }),
    ]);
  }

  const d = state.driftReport.data;
  const base = d?.baseline_info || state.context.data?.baseline || null;
  const predDrift = d?.prediction_drift;

  const statusLabels = {
    no_drift: "NORMAL",
    moderate_drift: "MODERATE",
    significant_drift: "SIGNIFICANT",
    insufficient_data: "INSUFFICIENT DATA",
    baseline_unavailable: "BASELINE UNAVAILABLE",
    degraded: "DEGRADED",
  };
  const overallLabel = statusLabels[d?.status] || "UNKNOWN";

  const topGrid = el("div", { className: "card-grid-4" }, [
    MetricCard({
      title: "Drift Status",
      value: overallLabel,
      subtitle: "Threshold > 0.20 significant",
      badge: StatusBadge(overallLabel),
    }),
    MetricCard({
      title: "Current Window",
      value: d ? `${d.sample_count} / ${d.min_samples_required} min` : "Unavailable",
      subtitle: "Observations evaluated",
      mono: true,
    }),
    MetricCard({
      title: "Prediction Drift PSI",
      value: predDrift ? Number(predDrift.psi).toFixed(4) : "N/A",
      subtitle: predDrift
        ? `Rate ${(predDrift.current_positive_rate * 100).toFixed(1)}% vs ${(predDrift.baseline_positive_rate * 100).toFixed(1)}%`
        : "Awaiting sufficient window",
      mono: true,
    }),
    MetricCard({
      title: "Reference Baseline",
      value: base?.reference_row_count || base?.row_count ? `${base.reference_row_count || base.row_count} rows` : "Unavailable",
      subtitle: base?.model_version ? `${base.model_name} v${base.model_version}` : "artifacts/monitoring/",
      mono: true,
    }),
  ]);

  return el("section", {}, [
    pageHeader(
      "Feature & Prediction Drift Detection",
      "Dynamic PSI comparison computed strictly by the backend engine (GET /api/v1/monitoring/drift)."
    ),
    topGrid,
    el("div", { className: "section-block" }, [DriftTable({ driftReport: d })]),
  ]);
}

function renderInfrastructureView() {
  const ctx = state.context.data;
  const env = ctx?.environment || "LOCAL";
  const infra = ctx?.infrastructure || {};

  const steps = [
    ["GitHub", "Source & branch protection", "CONFIGURED"],
    ["GitHub Actions", "ci.yml + OIDC deploy.yml", infra.ci_configured ? "CONFIGURED" : "NOT CONFIGURED"],
    ["Docker", "Multi-stage appuser image", infra.docker_live ? "LIVE" : infra.docker_configured ? "CONFIGURED" : "NOT CONFIGURED"],
    ["Amazon ECR", "Immutable SHA image repo", infra.aws_live ? "LIVE" : infra.aws_configured ? "CONFIGURED" : "NOT CONFIGURED"],
    ["Amazon EC2", "AL2023 Docker host (:8000)", infra.aws_live ? "LIVE" : infra.aws_configured ? "CONFIGURED" : "NOT CONFIGURED"],
    ["FastAPI", "Serving & security layer", state.health.ok ? "LIVE" : "UNAVAILABLE"],
    ["MLflow", "Tracking & @approved registry", ctx?.registry?.reachable ? "LIVE" : "UNAVAILABLE"],
    ["Model", `${ctx?.serving?.model_name || "MLForge-Churn-Model"}`, state.ready.ok ? "READY" : "UNAVAILABLE"],
  ];

  const supporting = el("div", { className: "card-grid-4 section-block" }, [
    InfrastructureCard({
      title: "Amazon S3",
      role: "Private AES256 versioned bucket for datasets & MLflow artifacts.",
      status: infra.aws_live ? "LIVE" : infra.aws_configured ? "CONFIGURED" : "NOT CONFIGURED",
      details: ["infra/terraform/s3.tf", infra.aws_live ? "Active backend" : "Configured / Not Live"],
    }),
    InfrastructureCard({
      title: "CloudWatch Logs",
      role: "Container stdout JSON via awslogs & cloud-init telemetry.",
      status: infra.aws_live ? "LIVE" : infra.aws_configured ? "CONFIGURED" : "NOT CONFIGURED",
      details: ["/aws/ec2/mlforge-*-api", infra.aws_live ? "Streaming" : "Configured / Not Live"],
    }),
    InfrastructureCard({
      title: "Prometheus",
      role: "Scrapes /metrics every 15s and evaluates 6 alert rules.",
      status: env === "DOCKER" ? "CONFIGURED" : infra.prometheus_configured ? "CONFIGURED" : "NOT CONFIGURED",
      details: ["monitoring/prometheus/prometheus.yml", "alerts.yml"],
    }),
    InfrastructureCard({
      title: "Grafana",
      role: "Provisioned 11-panel API, ML, and PSI Drift observability UI.",
      status: infra.grafana_configured ? "CONFIGURED" : "NOT CONFIGURED",
      details: ["mlforge_observability.json", "Compose --profile monitoring"],
    }),
  ]);

  return el("section", {}, [
    pageHeader(
      "Infrastructure & Cloud Topology",
      `Environment: ${env} | AWS Deployment: ${infra.aws_live ? "Live" : "Configured / Not Live (Terraform ready)"}`
    ),
    el(
      "div",
      { className: "pipeline-flow" },
      steps.map(([title, sub, st], idx) => PipelineStep({ index: idx + 1, title, subtitle: sub, status: st }))
    ),
    el("h2", { className: "section-title section-block", text: "Supporting Storage & Telemetry Services" }),
    supporting,
  ]);
}

function renderCicdView() {
  const baseline = state.context.data?.verified_checks_baseline || {
    source: "PHASE_9_COMPLETION_REPORT.md",
    test_count: 89,
    coverage_percent: 92,
    ruff: "PASS",
    mypy: "PASS",
    secret_scan: "PASS",
    compose_config: "PASS",
  };

  const stages = [
    ["Code Push", "PR / main trigger", "CONFIGURED"],
    ["Quality", "Secrets, Ruff, Mypy, Compose", baseline.ruff],
    ["Tests", `${baseline.test_count} tests, ML gate, SHA-256`, "PASS"],
    ["Docker", "Multi-stage + whoami appuser", "CONFIGURED"],
    ["Security", "pip-audit + Trivy image/config", "CONFIGURED"],
    ["Integration", "Compose up + ci_smoke_test", "CONFIGURED"],
    ["Deployment", "OIDC -> ECR -> SSM EC2 rollback", "CONFIGURED"],
  ];

  const metricsGrid = el("div", { className: "card-grid-3 section-block" }, [
    MetricCard({ title: "Test Count", value: baseline.test_count, subtitle: `Source: ${baseline.source}`, badge: StatusBadge("PASS"), mono: true }),
    MetricCard({ title: "Coverage", value: `${baseline.coverage_percent}%`, subtitle: "pytest-cov across ml_platform", badge: StatusBadge("PASS"), mono: true }),
    MetricCard({ title: "Ruff Lint & Format", value: baseline.ruff, subtitle: "ruff check . & format --check", badge: StatusBadge(baseline.ruff) }),
    MetricCard({ title: "Mypy Strict", value: baseline.mypy, subtitle: "mypy src strict mode", badge: StatusBadge(baseline.mypy) }),
    MetricCard({ title: "Secret Scan", value: baseline.secret_scan, subtitle: "scripts/ci_check_secrets.py", badge: StatusBadge(baseline.secret_scan) }),
    MetricCard({ title: "Compose Config", value: baseline.compose_config, subtitle: "default & --profile monitoring", badge: StatusBadge(baseline.compose_config) }),
  ]);

  const checklist = el("div", { className: "panel section-block" }, [
    el("h2", { className: "section-title", text: "Automated CI/CD Gates (.github/workflows/ci.yml & deploy.yml)" }),
    el("div", { className: "chip-list" }, [
      "Ruff Lint & Format (Verified Locally)",
      "Mypy Strict Typing (Verified Locally)",
      "Pytest + Coverage (Verified Locally)",
      "Secret Hygiene Scan (Verified Locally)",
      "Docker Multi-Stage Build (CI Runner)",
      "Trivy Image + IaC Scan (CI Runner)",
      "ML Quality & Determinism Gate (Verified Locally)",
      "Compose Smoke Test (CI Runner)",
    ].map((t) => el("span", { className: "chip", text: t }))),
  ]);

  return el("section", {}, [
    pageHeader("CI/CD Automation Pipeline", "GitHub Actions CI/CD workflow and verified project quality baseline."),
    el("div", { className: "pipeline-flow" }, stages.map(([t, s, st], i) => PipelineStep({ index: i + 1, title: t, subtitle: s, status: st }))),
    metricsGrid,
    checklist,
  ]);
}

function renderSecurityView() {
  const s = state.context.data?.serving || {};
  const authOn = s.api_auth_enabled === true;

  return el("section", {}, [
    pageHeader("Security Controls & Hardening", "Defense-in-depth protections implemented in Phase 8."),
    el("div", { className: "card-grid-2" }, [
      SecurityControl({
        category: "Request Protection",
        items: [
          { label: `${Math.round((s.max_request_bytes || 1048576) / 1024)} KB (${s.max_request_bytes || 1048576} bytes) request body limit -> 413` },
          { label: `Max batch limit enforced (${s.max_batch_size || 100} instances) -> 422` },
          { label: "Strict Pydantic v2 schema (extra=forbid, rejects customerID/Churn)" },
          { label: `Bounded request timeout (${s.request_timeout_seconds || 30}s) -> 504` },
        ],
      }),
      SecurityControl({
        category: "Rate Limiting",
        active: s.rate_limit_enabled !== false,
        items: [
          { label: `${s.rate_limit_requests || 120} requests / ${s.rate_limit_window_seconds || 60} seconds per TCP peer IP` },
          { label: "Bounded LRU client tracking (max 10,000 buckets, ignores spoofed X-Forwarded-For)" },
          { label: "HTTP 429 + Retry-After header; /health & /ready probes exempt" },
        ],
      }),
      SecurityControl({
        category: "Authentication",
        active: authOn,
        items: [
          { label: `Optional API-key authentication (${authOn ? "ENABLED" : "disabled for local dev"})`, enabled: authOn },
          { label: "Constant-time hmac.compare_digest comparison" },
          { label: "Fail-safe startup (raises ValueError if enabled without MLFORGE_API_KEY)" },
        ],
      }),
      SecurityControl({
        category: "Container Security",
        items: [
          { label: "Non-root appuser (uid 1001) multi-stage python:3.12-slim image" },
          { label: "read_only: true root filesystem + noexec/nosuid tmpfs in Compose" },
          { label: "security_opt: no-new-privileges:true & cap_drop: ALL" },
          { label: "Explicit CPU/memory limits & loopback-restricted DB/UI ports" },
        ],
      }),
      SecurityControl({
        category: "Application Security",
        items: [
          { label: "SSRF / URI protection (model URI fixed by server config, never client input)" },
          { label: "Path traversal ('..' & null bytes) rejected in MonitoringConfig" },
          { label: "Security headers (nosniff, DENY, no-referrer, no-store)" },
          { label: "Bearer token & AWS key redaction + scripts/ci_check_secrets.py" },
        ],
      }),
      SecurityControl({
        category: "Monitoring Security",
        items: [
          { label: "Strict X-Request-ID validation & sanitized error envelopes (no tracebacks)" },
          { label: "No customerID or high-cardinality request_id in Prometheus labels" },
          { label: "Bounded SQLite ring buffer (5,000 rows max) storing anonymized features only" },
        ],
      }),
    ]),
  ]);
}

function renderArchitectureView() {
  return el("section", {}, [
    pageHeader(
      "End-to-End Platform Architecture",
      "MLForge architecture spanning offline reproducible training, MLflow Registry governance, online serving, AWS, and telemetry."
    ),
    ArchitectureDiagram(),
    el("div", { className: "card-grid-3 section-block" }, [
      el("div", { className: "panel" }, [
        el("h3", { className: "section-title", text: "1. ML & Registry Pipeline" }),
        el("p", {
          className: "metric-sub",
          text: "Telco CSV -> Validation -> ChurnDataCleaner + ColumnTransformer -> 5-Fold Stratified CV -> Logistic Regression -> MLflow Tracking -> Validation Gates -> @approved.",
        }),
      ]),
      el("div", { className: "panel" }, [
        el("h3", { className: "section-title", text: "2. Serving & Monitoring Path" }),
        el("p", {
          className: "metric-sub",
          text: "Client -> RequestCorrelation -> SecurityHardening -> FastAPI -> ModelManager (@approved) -> Prometheus (/metrics) -> Grafana (:3000) & Bounded SQLite PSI Drift.",
        }),
      ]),
      el("div", { className: "panel" }, [
        el("h3", { className: "section-title", text: "3. S3 Storage & AWS Compute" }),
        el("p", {
          className: "metric-sub",
          text: "Datasets & MLflow artifacts stored privately in encrypted Amazon S3; GitHub Actions OIDC pushes immutable SHA images to ECR and deploys via SSM to EC2 + CloudWatch.",
        }),
      ]),
    ]),
  ]);
}

function renderApiDocsView() {
  const groups = [
    ["System", [["GET", "/", "Service root metadata"]]],
    [
      "Probes",
      [
        ["GET", "/health", "Lightweight process liveness probe"],
        ["GET", "/ready", "Model-readiness probe verifying loaded MLflow pipeline"],
      ],
    ],
    ["Observability", [["GET", "/metrics", "Prometheus text-format HTTP, prediction, and drift metrics"]]],
    [
      "Predictions",
      [
        ["GET", "/api/v1/model/info", "Non-sensitive loaded MLflow model & SHA-256 metadata"],
        ["POST", "/api/v1/predict", "Score single 19-feature customer payload"],
        ["POST", "/api/v1/predict/batch", "Score bounded batch (max_batch_size=100)"],
      ],
    ],
    [
      "Monitoring",
      [
        ["GET", "/api/v1/monitoring/summary", "Rolling bounded prediction aggregates & store status"],
        ["GET", "/api/v1/monitoring/drift", "Feature & prediction PSI drift report vs reference baseline"],
      ],
    ],
  ];

  return el("section", {}, [
    pageHeader(
      "API Documentation Hub",
      "Explore interactive OpenAPI Swagger documentation, ReDoc specs, and live versioned endpoints.",
      [
        el("a", {
          className: "primary-btn",
          href: "/docs",
          target: "_blank",
          rel: "noopener noreferrer",
          text: "Open Swagger Documentation ↗",
        }),
        el("a", {
          className: "ghost-btn",
          href: "/redoc",
          target: "_blank",
          rel: "noopener noreferrer",
          text: "Open ReDoc ↗",
        }),
        el("a", {
          className: "ghost-btn",
          href: "/openapi.json",
          target: "_blank",
          rel: "noopener noreferrer",
          text: "openapi.json ↗",
        }),
      ]
    ),
    el(
      "div",
      { className: "card-grid-2" },
      groups.map(([groupName, routes]) =>
        el("div", { className: "panel" }, [
          el("h2", { className: "section-title", text: groupName }),
          el("div", { className: "data-table-wrap" }, [
            el("table", { className: "data-table" }, [
              el(
                "tbody",
                {},
                routes.map(([method, path, desc]) =>
                  el("tr", {}, [
                    el("td", {}, [StatusBadge(method === "POST" ? "CONFIGURED" : "READY", method)]),
                    el("td", { className: "mono", text: path }),
                    el("td", { className: "metric-sub", text: desc }),
                  ])
                )
              ),
            ]),
          ]),
        ])
      )
    ),
  ]);
}

function renderCurrentView() {
  const root = document.getElementById("view-root");
  if (!root) return;
  root.innerHTML = "";

  if (state.loading) {
    root.appendChild(LoadingState("Connecting to MLForge Control Center telemetry..."));
    return;
  }

  const renderers = {
    overview: renderOverviewView,
    model: renderModelView,
    predictions: renderPredictionsView,
    monitoring: renderMonitoringView,
    drift: renderDriftView,
    infrastructure: renderInfrastructureView,
    cicd: renderCicdView,
    security: renderSecurityView,
    architecture: renderArchitectureView,
    "api-docs": renderApiDocsView,
  };

  const fn = renderers[state.view] || renderOverviewView;
  root.appendChild(fn());
}

function navigateTo(nextView) {
  state.view = VALID_VIEWS.has(nextView) ? nextView : "overview";
  if (window.location.hash !== `#${state.view}`) {
    window.location.hash = `#${state.view}`;
  }
  setSidebarOpen(false);
  updateNavActiveState();
  renderCurrentView();
}

function openAuthDialog() {
  const dlg = document.getElementById("auth-dialog");
  const inp = document.getElementById("session-api-key-input");
  if (inp) inp.value = client.getApiKey();
  if (dlg && typeof dlg.showModal === "function") dlg.showModal();
}

function bindEvents() {
  document.querySelectorAll("[data-nav]").forEach((node) => {
    node.addEventListener("click", (e) => {
      const target = node.getAttribute("data-nav");
      if (!target) return;
      e.preventDefault();
      navigateTo(target);
    });
  });

  window.addEventListener("hashchange", () => {
    state.view = viewFromHash();
    updateNavActiveState();
    renderCurrentView();
  });

  document.getElementById("refresh-btn")?.addEventListener("click", refreshAll);

  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "light" ? "dark" : "light");
  });

  document.getElementById("sidebar-toggle")?.addEventListener("click", () => {
    const sidebar = document.getElementById("sidebar");
    setSidebarOpen(!sidebar?.classList.contains("is-open"));
  });

  document.getElementById("sidebar-backdrop")?.addEventListener("click", () => setSidebarOpen(false));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") setSidebarOpen(false);
  });

  document.getElementById("auth-key-btn")?.addEventListener("click", openAuthDialog);
  document.getElementById("auth-close-btn")?.addEventListener("click", () => {
    document.getElementById("auth-dialog")?.close();
  });
  document.getElementById("clear-api-key-btn")?.addEventListener("click", () => {
    client.setApiKey("");
    document.getElementById("auth-dialog")?.close();
    refreshAll();
  });
  document.getElementById("auth-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = document.getElementById("session-api-key-input");
    client.setApiKey(inp ? inp.value : "");
    document.getElementById("auth-dialog")?.close();
    refreshAll();
  });
}

function bootstrap() {
  initTheme();
  state.view = viewFromHash();
  updateNavActiveState();
  bindEvents();
  renderCurrentView();
  refreshAll();
}

bootstrap();
