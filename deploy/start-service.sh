#!/usr/bin/env bash
# Start the database-free litter analysis service (backend/service/app.py). No database, no frontend.
# Needs: python3 -m pip install -r requirements-service.txt ; the model at models/litter_yolo/v3_store_cctv/best.pt
# (or LDM_MODEL_PATH); AWS credentials from the standard chain (environment / .env, AWS profile, or IAM role).
# Optional: LDM_S3_BUCKET (default yk-litter-detection-data), AWS_REGION (default ap-south-1), LDM_S3_PREFIX,
# LDM_STORE_CONFIG, LDM_MAX_UPLOAD_MB.   Usage: deploy/start-service.sh [port] [host]
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8100}"; HOST="${2:-127.0.0.1}"
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
export PYTHONUNBUFFERED=1
exec "$PY" -m uvicorn backend.service.app:app --host "$HOST" --port "$PORT"
