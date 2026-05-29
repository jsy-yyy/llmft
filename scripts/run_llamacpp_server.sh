#!/usr/bin/env bash
set -euo pipefail

# Run llama.cpp server on a local GGUF model.
#
# Env vars (with defaults):
#   GGUF_MODEL        Path to a .gguf model file (if not set, will pick first from $GGUF_OUT)
#   GGUF_OUT          Directory containing .gguf files (used if GGUF_MODEL not set)
#   LLAMACPP_DIR      Path to local llama.cpp repo (to locate server binary if not installed)
#   LLAMA_HOST        Host to bind (default: 0.0.0.0)
#   LLAMA_PORT        Port to bind (default: 8002)
#   LLAMA_CTX         Context length (default: 4096)
#   LLAMA_NGL         Number of GPU layers (default: 0)
#   LLAMA_EXTRA_ARGS  Extra args to pass to server (optional)
#
# Example:
#   GGUF_OUT=./gguf-out \
#   LLAMACPP_DIR=~/src/llama.cpp \
#   ./scripts/run_llamacpp_server.sh

LLAMA_HOST="${LLAMA_HOST:-0.0.0.0}"
LLAMA_PORT="${LLAMA_PORT:-8002}"
LLAMA_CTX="${LLAMA_CTX:-4096}"
LLAMA_NGL="${LLAMA_NGL:-0}"
LLAMA_EXTRA_ARGS=${LLAMA_EXTRA_ARGS:-}

GGUF_MODEL="${GGUF_MODEL:-}"
if [[ -z "${GGUF_MODEL}" ]]; then
  GGUF_OUT="${GGUF_OUT:-}"
  if [[ -z "${GGUF_OUT}" ]]; then
    echo "[llama.cpp] Set GGUF_MODEL or GGUF_OUT to locate a .gguf file" >&2
    exit 1
  fi
  if [[ ! -d "${GGUF_OUT}" ]]; then
    echo "[llama.cpp] GGUF_OUT does not exist: ${GGUF_OUT}" >&2
    exit 1
  fi
  GGUF_MODEL=$(ls -1 "${GGUF_OUT}"/*.gguf 2>/dev/null | head -n 1 || true)
  if [[ -z "${GGUF_MODEL}" ]]; then
    echo "[llama.cpp] No .gguf files found in ${GGUF_OUT}" >&2
    exit 1
  fi
fi

if [[ ! -f "${GGUF_MODEL}" ]]; then
  echo "[llama.cpp] GGUF model not found: ${GGUF_MODEL}" >&2
  exit 1
fi

# Try to find server binary: prefer llama.cpp build outputs, fallback to PATH.
SERVER_BIN=""
if [[ -n "${LLAMACPP_DIR:-}" ]]; then
  if [[ -x "${LLAMACPP_DIR}/build/bin/llama-server" ]]; then
    SERVER_BIN="${LLAMACPP_DIR}/build/bin/llama-server"
  elif [[ -x "${LLAMACPP_DIR}/build/bin/server" ]]; then
    SERVER_BIN="${LLAMACPP_DIR}/build/bin/server"
  elif [[ -x "${LLAMACPP_DIR}/bin/llama-server" ]]; then
    SERVER_BIN="${LLAMACPP_DIR}/bin/llama-server"
  elif [[ -x "${LLAMACPP_DIR}/bin/server" ]]; then
    SERVER_BIN="${LLAMACPP_DIR}/bin/server"
  elif [[ -x "${LLAMACPP_DIR}/server" ]]; then
    SERVER_BIN="${LLAMACPP_DIR}/server"
  elif [[ -x "${LLAMACPP_DIR}/llama-server" ]]; then
    SERVER_BIN="${LLAMACPP_DIR}/llama-server"
  fi
fi

if [[ -z "${SERVER_BIN}" ]]; then
  if command -v llama-server >/dev/null 2>&1; then
    SERVER_BIN="$(command -v llama-server)"
  elif command -v server >/dev/null 2>&1; then
    SERVER_BIN="$(command -v server)"
  fi
fi

if [[ -z "${SERVER_BIN}" ]]; then
  echo "[llama.cpp] Could not find server binary. Build llama.cpp and set LLAMACPP_DIR or ensure llama-server/server is in PATH." >&2
  exit 1
fi

echo "[llama.cpp] Starting server on ${LLAMA_HOST}:${LLAMA_PORT} with model: ${GGUF_MODEL}"

CMD=("${SERVER_BIN}" \
  --host "${LLAMA_HOST}" \
  --port "${LLAMA_PORT}" \
  --model "${GGUF_MODEL}" \
  --ctx-size "${LLAMA_CTX}" \
  --gpu-layers "${LLAMA_NGL}")

if [[ -n "${LLAMA_EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA=( ${LLAMA_EXTRA_ARGS} )
  CMD+=("${EXTRA[@]}")
fi

echo "[llama.cpp] $ ${CMD[*]}"
exec "${CMD[@]}"

