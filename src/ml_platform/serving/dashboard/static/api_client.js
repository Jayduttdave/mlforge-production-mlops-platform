/**
 * Centralized API client & Prometheus text-format parser for MLForge Control Center.
 */

const SESSION_KEY_STORAGE = "mlforge_session_api_key";

export class ApiError extends Error {
  constructor({ status, errorCode, message, requestId = null, retryAfter = null }) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
    this.requestId = requestId;
    this.retryAfter = retryAfter;
  }
}

export function friendlyErrorMessage(status, errorCode, serverMsg, retryAfter) {
  if (status === 0) {
    return "API service is unreachable. Verify Uvicorn/Docker is running and accessible.";
  }
  if (status === 401) {
    return "Authentication required: supply a valid X-API-Key using the Auth button in the top bar.";
  }
  if (status === 403) {
    return "Access denied for this endpoint under current API credentials.";
  }
  if (status === 413) {
    return serverMsg || "Payload exceeds configured MLFORGE_MAX_REQUEST_BYTES limit.";
  }
  if (status === 422) {
    return serverMsg || "Input schema validation failed. Check required 19 features and bounds.";
  }
  if (status === 429) {
    const waitText = retryAfter ? ` Retry after ${retryAfter}s.` : "";
    return `Rate limit exceeded (HTTP 429).${waitText}`;
  }
  if (status === 503) {
    return serverMsg || "Model is currently unavailable (MLflow model not loaded or unhealthy).";
  }
  if (status === 504) {
    return "Request exceeded server processing timeout (HTTP 504).";
  }
  if (status >= 500) {
    return serverMsg || "Internal server error during processing. Check logs using the Request ID.";
  }
  return serverMsg || `Unexpected API error (HTTP ${status || "unknown"}).`;
}

export function parsePrometheusMetrics(metricsText) {
  const result = {
    httpRequestsTotal: 0,
    httpErrorCount: 0,
    httpStatusCounts: {},
    predictionTotal: 0,
    predictionYes: 0,
    predictionNo: 0,
    batchSuccess: 0,
    batchError: 0,
    predictionErrors: 0,
    monitoringWriteErrors: 0,
    monitoringStoreDegraded: 0,
    driftStatusCode: null,
    driftedFeaturesCount: 0,
    predictionDriftPsi: null,
    latencyBuckets: [],
  };

  if (!metricsText || typeof metricsText !== "string") {
    return result;
  }

  const lineRegex = /^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)/;
  const labelRegex = /([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"/g;
  const bucketsMap = new Map();

  for (const rawLine of metricsText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const match = lineRegex.exec(line);
    if (!match) continue;

    const metricName = match[1];
    const labelsStr = match[2] || "";
    const val = Number(match[3]);
    if (!Number.isFinite(val)) continue;

    const labels = {};
    if (labelsStr) {
      let lm;
      while ((lm = labelRegex.exec(labelsStr)) !== null) {
        labels[lm[1]] = lm[2];
      }
    }

    if (metricName === "mlforge_http_requests_total") {
      result.httpRequestsTotal += val;
      const code = labels.status_code || "unknown";
      result.httpStatusCounts[code] = (result.httpStatusCounts[code] || 0) + val;
      if (code.startsWith("4") || code.startsWith("5")) {
        result.httpErrorCount += val;
      }
    } else if (metricName === "mlforge_predictions_total") {
      result.predictionTotal += val;
      if (labels.outcome === "Yes") result.predictionYes += val;
      if (labels.outcome === "No") result.predictionNo += val;
    } else if (metricName === "mlforge_batch_predictions_total") {
      if (labels.status === "success") result.batchSuccess += val;
      else if (labels.status === "error") result.batchError += val;
    } else if (metricName === "mlforge_prediction_errors_total") {
      result.predictionErrors += val;
    } else if (metricName === "mlforge_monitoring_write_errors_total") {
      result.monitoringWriteErrors += val;
    } else if (metricName === "mlforge_monitoring_store_degraded") {
      result.monitoringStoreDegraded = val;
    } else if (metricName === "mlforge_drift_status_code") {
      result.driftStatusCode = val;
    } else if (metricName === "mlforge_drifted_features_count") {
      result.driftedFeaturesCount = val;
    } else if (metricName === "mlforge_prediction_drift_psi") {
      result.predictionDriftPsi = val;
    } else if (metricName === "mlforge_http_request_latency_seconds_bucket") {
      const le = labels.le;
      if (le) {
        bucketsMap.set(le, (bucketsMap.get(le) || 0) + val);
      }
    }
  }

  result.latencyBuckets = Array.from(bucketsMap.entries())
    .filter(([le]) => le !== "+Inf")
    .map(([le, count]) => ({ label: `<= ${le}s`, value: count }));

  return result;
}

export class MLForgeApiClient {
  constructor(timeoutMs = 12000) {
    this.timeoutMs = timeoutMs;
  }

  getApiKey() {
    try {
      return window.sessionStorage.getItem(SESSION_KEY_STORAGE) || "";
    } catch {
      return "";
    }
  }

  setApiKey(key) {
    try {
      const cleaned = (key || "").trim();
      if (cleaned) {
        window.sessionStorage.setItem(SESSION_KEY_STORAGE, cleaned);
      } else {
        window.sessionStorage.removeItem(SESSION_KEY_STORAGE);
      }
    } catch {
      // Ignore storage restriction
    }
  }

  async _request(path, { method = "GET", body = null, responseType = "json" } = {}) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), this.timeoutMs);

    const headers = {};
    const apiKey = this.getApiKey();
    if (apiKey) {
      headers["X-API-Key"] = apiKey;
    }
    if (body !== null) {
      headers["Content-Type"] = "application/json";
    }

    let response;
    try {
      response = await window.fetch(path, {
        method,
        headers,
        body: body !== null ? JSON.stringify(body) : null,
        signal: controller.signal,
      });
    } catch (err) {
      window.clearTimeout(timer);
      const isAbort = err && err.name === "AbortError";
      throw new ApiError({
        status: isAbort ? 504 : 0,
        errorCode: isAbort ? "CLIENT_TIMEOUT" : "API_UNREACHABLE",
        message: isAbort
          ? "Request timed out waiting for MLForge API response."
          : friendlyErrorMessage(0, "API_UNREACHABLE", null, null),
      });
    }

    window.clearTimeout(timer);
    const requestId = response.headers.get("X-Request-ID");
    const retryAfter = response.headers.get("Retry-After");

    if (!response.ok) {
      let errorCode = `HTTP_${response.status}`;
      let serverMsg = "";
      try {
        const errJson = await response.json();
        errorCode = errJson.error_code || errorCode;
        serverMsg = errJson.message || "";
      } catch {
        // Fallback when non-JSON error
      }
      throw new ApiError({
        status: response.status,
        errorCode,
        message: friendlyErrorMessage(response.status, errorCode, serverMsg, retryAfter),
        requestId,
        retryAfter,
      });
    }

    const data = responseType === "text" ? await response.text() : await response.json();
    return {
      data,
      status: response.status,
      requestId,
      timestampUtc: new Date().toISOString(),
    };
  }

  getHealth() {
    return this._request("/health");
  }

  getReady() {
    return this._request("/ready");
  }

  getModelInfo() {
    return this._request("/api/v1/model/info");
  }

  getDashboardContext() {
    return this._request("/dashboard/api/context");
  }

  getMonitoringSummary(windowSize = null) {
    const query = windowSize ? `?window_size=${encodeURIComponent(windowSize)}` : "";
    return this._request(`/api/v1/monitoring/summary${query}`);
  }

  getMonitoringDrift(windowSize = null) {
    const query = windowSize ? `?window_size=${encodeURIComponent(windowSize)}` : "";
    return this._request(`/api/v1/monitoring/drift${query}`);
  }

  async getMetricsParsed() {
    const res = await this._request("/metrics", { responseType: "text" });
    return {
      ...res,
      parsed: parsePrometheusMetrics(res.data),
    };
  }

  predictSingle(payload) {
    return this._request("/api/v1/predict", { method: "POST", body: payload });
  }

  predictBatch(instances) {
    return this._request("/api/v1/predict/batch", {
      method: "POST",
      body: { instances },
    });
  }
}
