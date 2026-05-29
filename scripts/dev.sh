#!/usr/bin/env bash
set -euo pipefail

# Development helper: load .env, start selected inference backend, then run API.
# Defaults to vLLM backend. Requires model paths to be set in environment.

ROOT_DIR=$(cd "$(dirname "$0")"/.. && pwd)

# Load .env if present
if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ROOT_DIR/.env"
  set +a
  echo "[dev] Loaded .env from $ROOT_DIR/.env"
else
  echo "[dev] .env not found. You can copy configs/.env.example to .env and edit."
fi

MODEL_BACKEND="${MODEL_BACKEND:-vllm}"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"

echo "[dev] Starting backend: ${MODEL_BACKEND}"

if [[ "$MODEL_BACKEND" == "vllm" ]]; then
  if [[ -z "${MODEL_PATH:-${MERGED_MODEL_OUT:-}}" ]]; then
    echo "[dev] ERROR: Set MODEL_PATH or MERGED_MODEL_OUT to a merged HF model directory." >&2
    exit 1
  fi
  "$ROOT_DIR/scripts/run_vllm_server.sh" &
  VLLM_PID=$!
  trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
elif [[ "$MODEL_BACKEND" == "llama_cpp" ]]; then
  if [[ -z "${GGUF_MODEL:-${GGUF_OUT:-}}" ]]; then
    echo "[dev] ERROR: Set GGUF_MODEL or GGUF_OUT to locate a .gguf file." >&2
    exit 1
  fi
  "$ROOT_DIR/scripts/run_llamacpp_server.sh" &
  LLAMA_PID=$!
  trap 'kill $LLAMA_PID 2>/dev/null || true' EXIT
else
  echo "[dev] Unknown MODEL_BACKEND: $MODEL_BACKEND" >&2
  exit 1
fi

echo "[dev] Starting API at http://${API_HOST}:${API_PORT}"
exec uvicorn llm_ft.api:app --host "$API_HOST" --port "$API_PORT" --reload

