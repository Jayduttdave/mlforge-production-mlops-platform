"""CI HTTP smoke and schema-regression test runner for the serving API."""

from __future__ import annotations

import argparse
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any

from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES, FEATURE_COLUMNS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml_platform.ci_smoke")


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: int = 5,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        parsed: dict[str, Any] = json.loads(raw) if raw else {}
        return int(err.code), parsed


def wait_for_ready(base_url: str, timeout_seconds: int = 180) -> dict[str, Any]:
    """Poll /health and /ready until the serving API reports ready."""
    deadline = time.monotonic() + timeout_seconds
    ready_url = f"{base_url.rstrip('/')}/ready"
    while time.monotonic() < deadline:
        try:
            code, body = _http_json(ready_url, timeout=5)
            if code == 200 and body.get("model_loaded") is True:
                return body
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            pass
        time.sleep(3)
    raise TimeoutError(f"API at {base_url} did not become ready within {timeout_seconds}s.")


def run_smoke_tests(base_url: str, timeout_seconds: int = 180) -> None:
    """Verify health, readiness, model metadata, deterministic predict, and schema errors."""
    root = base_url.rstrip("/")

    ready_body = wait_for_ready(root, timeout_seconds=timeout_seconds)
    logger.info("Readiness verified: %s", ready_body)

    health_code, health_body = _http_json(f"{root}/health")
    assert health_code == 200 and health_body.get("status") == "ok", health_body

    info_code, info_body = _http_json(f"{root}/api/v1/model/info")
    assert info_code == 200, info_body
    assert info_body["model_name"] == "MLForge-Churn-Model", info_body
    assert info_body["alias"] == "approved", info_body
    assert info_body["version"] == ready_body["version"], info_body
    assert info_body["signature_inputs"] == list(FEATURE_COLUMNS), info_body
    assert "customerID" not in info_body["signature_inputs"]
    assert "Churn" not in info_body["signature_inputs"]

    pred_code, pred_body = _http_json(
        f"{root}/api/v1/predict",
        method="POST",
        payload=EXAMPLE_CHURN_FEATURES,
    )
    assert pred_code == 200, pred_body
    assert pred_body["prediction"] in (0, 1), pred_body
    assert pred_body["prediction_label"] in ("No", "Yes"), pred_body
    prob = float(pred_body["probability"])
    assert 0.0 <= prob <= 1.0, pred_body
    assert pred_body["model"]["version"] == info_body["version"], pred_body

    # Schema regression checks: customerID and missing required fields must return 422
    bad_id_code, bad_id_body = _http_json(
        f"{root}/api/v1/predict",
        method="POST",
        payload={**EXAMPLE_CHURN_FEATURES, "customerID": "CUST-0001"},
    )
    assert bad_id_code == 422 and bad_id_body.get("error_code") == "VALIDATION_ERROR", bad_id_body

    missing_field_payload = {k: v for k, v in EXAMPLE_CHURN_FEATURES.items() if k != "Contract"}
    missing_code, missing_body = _http_json(
        f"{root}/api/v1/predict",
        method="POST",
        payload=missing_field_payload,
    )
    assert missing_code == 422 and missing_body.get("error_code") == "VALIDATION_ERROR", (
        missing_body
    )

    logger.info(
        "Smoke tests PASSED (model=%s@%s v%s, prediction=%s, probability=%.6f)",
        info_body["model_name"],
        info_body["alias"],
        info_body["version"],
        pred_body["prediction_label"],
        prob,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CI smoke tests against MLForge API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    run_smoke_tests(base_url=args.base_url, timeout_seconds=args.timeout)


if __name__ == "__main__":
    main()
