#!/usr/bin/env bash
set -euo pipefail

# Run vLLM OpenAI-compatible server on a local merged HF model directory.
#
# Env vars (with defaults):
#   MODEL_PATH                        Path to merged HF model dir (defaults to $MERGED_MODEL_OUT)
#   VLLM_HOST                         Host to bind (default: 0.0.0.0)
#   VLLM_PORT                         Port to bind (default: 8001)
#   VLLM_MODEL_NAME                   Served model name override (optional)
#   VLLM_MAX_MODEL_LEN                Max context length (default: 8192)
#   VLLM_GPU_MEMORY_UTILIZATION       Fraction of GPU mem to use (default: 0.8)
#   VLLM_TENSOR_PARALLEL_SIZE         Tensor parallel size (default: count of CUDA_VISIBLE_DEVICES; else 1)
#   VLLM_SWAP_SPACE                   CPU swap space in GiB for KV (optional; default: unset)
#   VLLM_QUANTIZATION                 Quantization mode (e.g., awq/gptq/marlin) (optional)
#   VLLM_CHAT_TEMPLATE                Chat template string or path to a .jinja file (optional; for chat-tuned models)
#   VLLM_MAX_NUM_SEQS                 Max number of sequences per step (optional; helps reduce sampler warmup mem)
#   VLLM_MAX_NUM_BATCHED_TOKENS       Max total batched tokens per step (optional)
#   VLLM_ENFORCE_EAGER                If set (non-empty), enforce PyTorch eager (disables CUDA graphs warmup)
#   VLLM_DTYPE                        Model dtype override (e.g., float16, bfloat16, auto)
#   VLLM_EXTRA_ARGS                   Extra args to pass to vLLM server (optional; appended last)
#
# Example:
#   CUDA_VISIBLE_DEVICES=2,3,4,5,6 \
#   MERGED_MODEL_OUT=./merged \
#   VLLM_MODEL_NAME=local-model \
#   ./scripts/run_vllm_server.sh

MODEL_PATH="${MODEL_PATH:-${MERGED_MODEL_OUT:-}}"
VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
VLLM_PORT="${VLLM_PORT:-8001}"
VLLM_MODEL_NAME="${VLLM_MODEL_NAME:-}"
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:-}
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"
VLLM_SWAP_SPACE="${VLLM_SWAP_SPACE:-}"
VLLM_QUANTIZATION="${VLLM_QUANTIZATION:-}"
VLLM_CHAT_TEMPLATE="${VLLM_CHAT_TEMPLATE:-}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-32}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-2048}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
VLLM_DTYPE="${VLLM_DTYPE:-float16}"


# Derive tensor parallel size: prefer explicit env, else infer from CUDA_VISIBLE_DEVICES, else 1
if [[ -n "${VLLM_TENSOR_PARALLEL_SIZE:-}" ]]; then
  VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE}"
else
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    # Count comma-separated device ids
    VLLM_TENSOR_PARALLEL_SIZE=$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")
  else
    VLLM_TENSOR_PARALLEL_SIZE=1
  fi
fi

if [[ -z "${MODEL_PATH}" ]]; then
  echo "[vllm] MODEL_PATH or MERGED_MODEL_OUT must be set to a local HF model dir" >&2
  exit 1
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[vllm] MODEL_PATH does not exist: ${MODEL_PATH}" >&2
  exit 1
fi

echo "[vllm] Starting OpenAI server on ${VLLM_HOST}:${VLLM_PORT} with model dir: ${MODEL_PATH}"

CMD=(python -m vllm.entrypoints.openai.api_server \
  --host "${VLLM_HOST}" \
  --port "${VLLM_PORT}" \
  --model "${MODEL_PATH}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
  --tensor-parallel-size "${VLLM_TENSOR_PARALLEL_SIZE}")

if [[ -n "${VLLM_MODEL_NAME}" ]]; then
  CMD+=(--served-model-name "${VLLM_MODEL_NAME}")
fi

if [[ -n "${VLLM_SWAP_SPACE}" ]]; then
  CMD+=(--swap-space "${VLLM_SWAP_SPACE}")
fi

if [[ -n "${VLLM_QUANTIZATION}" ]]; then
  CMD+=(--quantization "${VLLM_QUANTIZATION}")
fi

CMD+=(--max-num-seqs "${VLLM_MAX_NUM_SEQS}")
CMD+=(--max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}")
CMD+=(--dtype "${VLLM_DTYPE}")
if [[ -n "${VLLM_ENFORCE_EAGER}" ]]; then CMD+=(--enforce-eager); fi

if [[ -n "${VLLM_CHAT_TEMPLATE}" ]]; then
  if [[ -f "${VLLM_CHAT_TEMPLATE}" ]]; then
    # Read file contents to avoid vLLM misinterpreting a file path as literal
    TEMPLATE_CONTENT=$(cat "${VLLM_CHAT_TEMPLATE}")
    CMD+=(--chat-template "${TEMPLATE_CONTENT}")
  else
    CMD+=(--chat-template "${VLLM_CHAT_TEMPLATE}")
  fi
fi

if [[ -n "${VLLM_EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA=( ${VLLM_EXTRA_ARGS} )
  CMD+=("${EXTRA[@]}")
fi

echo "[vllm] $ ${CMD[*]}"
exec "${CMD[@]}"
