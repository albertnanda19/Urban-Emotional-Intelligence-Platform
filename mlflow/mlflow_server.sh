#!/usr/bin/env bash
set -euo pipefail

mlflow server           --host 0.0.0.0           --port 5000           --backend-store-uri "${MLFLOW_BACKEND_STORE_URI:-postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@${POSTGRES_HOST}:${POSTGRES_PORT}/${POSTGRES_DB}}"           --default-artifact-root "${MLFLOW_ARTIFACT_ROOT:-s3://ueip-artifacts}"
