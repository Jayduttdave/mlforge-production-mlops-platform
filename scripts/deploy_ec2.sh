#!/bin/bash
set -euo pipefail

# Executed on EC2 via AWS SSM Run Command during Phase 6 deployment or rollback.
# Expects IMAGE_TAG as first argument (immutable Git SHA).
IMAGE_TAG="${1:?Usage: deploy_ec2.sh <immutable_image_tag>}"

source /opt/mlforge/cloud.env

ECR_REGISTRY="${ECR_REPOSITORY_URL%%/*}"
TARGET_IMAGE="${ECR_REPOSITORY_URL}:${IMAGE_TAG}"
PREV_IMAGE_FILE="/opt/mlforge/current_image.txt"
PREV_IMAGE=""
if [[ -f "${PREV_IMAGE_FILE}" ]]; then
  PREV_IMAGE="$(cat "${PREV_IMAGE_FILE}")"
fi

echo "Authenticating to ECR ${ECR_REGISTRY} in ${AWS_REGION}..."
aws ecr get-login-password --region "${AWS_REGION}" | docker login --username AWS --password-stdin "${ECR_REGISTRY}"

echo "Pulling immutable image ${TARGET_IMAGE}..."
docker pull "${TARGET_IMAGE}"

# Ensure internal MLflow container is running before initializing or serving
if ! docker ps --format '{{.Names}}' | grep -qx 'mlforge-mlflow'; then
  echo "ERROR: mlforge-mlflow container is not running on EC2."
  exit 1
fi

# Download verified dataset from S3 for first-time @approved initialization if needed
mkdir -p /opt/mlforge/data
chmod 755 /opt/mlforge/data
if aws s3 ls "s3://${S3_BUCKET}/datasets/raw/telco_customer_churn.csv" >/dev/null 2>&1; then
  aws s3 cp "s3://${S3_BUCKET}/datasets/raw/telco_customer_churn.csv" /opt/mlforge/data/telco_customer_churn.csv
  chmod 644 /opt/mlforge/data/telco_customer_churn.csv
fi

# Idempotently initialize @approved model in MLflow (artifacts stored in S3)
docker run --rm \
  --network mlforge-cloud \
  -v /opt/mlforge/data:/tmp/mlforge_data \
  -e MLFLOW_TRACKING_URI="http://mlflow:5000" \
  -e MLFORGE_SERVING_MODEL_NAME="${MLFORGE_SERVING_MODEL_NAME}" \
  -e MLFORGE_SERVING_MODEL_ALIAS="${MLFORGE_SERVING_MODEL_ALIAS}" \
  -e MLFORGE_DATASET_PATH="/tmp/mlforge_data/telco_customer_churn.csv" \
  -e MLFORGE_OUTPUT_DIR="/tmp/mlforge_artifacts" \
  "${TARGET_IMAGE}" \
  python scripts/init_mlflow_registry.py

start_api_container() {
  local image_ref="$1"
  local tag_label="${image_ref##*:}"
  docker rm -f mlforge-api >/dev/null 2>&1 || true
  docker run -d \
    --name mlforge-api \
    --network mlforge-cloud \
    --restart unless-stopped \
    -p "${API_PORT}:8000" \
    -e MLFLOW_TRACKING_URI="http://mlflow:5000" \
    -e MLFORGE_SERVING_MODEL_NAME="${MLFORGE_SERVING_MODEL_NAME}" \
    -e MLFORGE_SERVING_MODEL_ALIAS="${MLFORGE_SERVING_MODEL_ALIAS}" \
    -e AWS_REGION="${AWS_REGION}" \
    --log-driver awslogs \
    --log-opt awslogs-region="${AWS_REGION}" \
    --log-opt awslogs-group="${API_LOG_GROUP}" \
    --log-opt awslogs-stream="mlforge-api-${tag_label}" \
    "${image_ref}"
}

verify_api_ready() {
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${API_PORT}/health" | grep -q '"status":"ok"' && \
       curl -fsS "http://127.0.0.1:${API_PORT}/ready" | grep -q '"model_loaded":true'; then
      return 0
    fi
    sleep 2
  done
  return 1
}

echo "Starting API container ${TARGET_IMAGE}..."
start_api_container "${TARGET_IMAGE}"

if ! verify_api_ready; then
  echo "ERROR: ${TARGET_IMAGE} failed /health or /ready verification."
  docker logs mlforge-api || true
  if [[ -n "${PREV_IMAGE}" && "${PREV_IMAGE}" != "${TARGET_IMAGE}" ]]; then
    echo "Rolling back to previous image ${PREV_IMAGE}..."
    start_api_container "${PREV_IMAGE}"
    verify_api_ready || true
  fi
  exit 1
fi

echo "${TARGET_IMAGE}" > "${PREV_IMAGE_FILE}"
echo "Deployment verified cleanly for ${TARGET_IMAGE}."
